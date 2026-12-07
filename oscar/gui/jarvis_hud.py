"""OSCAR desktop HUD server, SSE event bus, and continuous hands-free voice controller.

Serves ``oscar/gui/hud.html`` over a local ``127.0.0.1`` HTTP + SSE server and
launches it in a standalone desktop app window (Edge/Chrome ``--app=`` mode or
default browser fallback).

Key design points:
- Hands-free voice loop runs continuously without pressing a button per turn.
- Streams microphone RMS levels and live partial ``faster-whisper`` transcripts
  over Server-Sent Events (SSE) while the user is speaking.
- Suppresses mic capture while TTS is speaking to prevent acoustic echo loops.
- Routes MEDIUM/HIGH safety confirmations to both voice and clickable HUD buttons
  simultaneously via ``ConfirmationBridge`` (fail-closed on timeout).
"""

from __future__ import annotations

import json
import logging
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
import webbrowser
from enum import Enum
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from oscar.config.settings import OscarSettings
from oscar.core.agent import AgentTurnResult, OscarAgent
from oscar.core.errors import AudioIOError, VoiceError
from oscar.tools.home_mock import MockHomeTool

logger = logging.getLogger(__name__)

HUD_HTML_PATH = Path(__file__).with_name("hud.html")


class HudState(str, Enum):
    """Visual states rendered by the Canvas2D arc-reactor HUD."""

    STANDBY = "STANDBY"
    LISTENING = "LISTENING"
    THINKING = "THINKING"
    CONFIRMING = "CONFIRMATION REQUIRED"
    SPEAKING = "SPEAKING"
    ERROR = "ALERT"


class ConfirmationBridge:
    """Thread-safe bridge connecting ``ConfirmationHandler`` to HUD buttons and voice."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._answer: str | None = None
        self._pending = False

    @property
    def is_pending(self) -> bool:
        with self._lock:
            return self._pending

    def begin_wait(self) -> None:
        with self._lock:
            self._answer = None
            self._pending = True
            self._event.clear()

    def submit_answer(self, text: str) -> bool:
        """Supply a confirmation answer from a HUD click, typed message, or voice."""
        with self._lock:
            if not self._pending:
                return False
            self._answer = text
            self._pending = False
            self._event.set()
            return True

    def wait_for_answer(self, timeout_seconds: float) -> str | None:
        """Block until an answer arrives or ``timeout_seconds`` elapses."""
        got_signal = self._event.wait(timeout=timeout_seconds)
        with self._lock:
            self._pending = False
            answer = self._answer
            self._answer = None
        if not got_signal:
            raise TimeoutError("Confirmation timed out in HUD.")
        return answer


class EventBroker:
    """Thread-safe fan-out broker for Server-Sent Events (SSE) clients."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._clients: list[queue.Queue[str]] = []

    def subscribe(self) -> queue.Queue[str]:
        q: queue.Queue[str] = queue.Queue(maxsize=256)
        with self._lock:
            self._clients.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[str]) -> None:
        with self._lock:
            if q in self._clients:
                self._clients.remove(q)

    def publish(self, event: dict[str, Any]) -> None:
        payload = f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        with self._lock:
            dead: list[queue.Queue[str]] = []
            for q in self._clients:
                try:
                    q.put_nowait(payload)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                self._clients.remove(q)


def find_app_browser() -> str | None:
    """Find Edge or Chrome executable for standalone ``--app=`` window mode."""
    candidates = [
        shutil.which("msedge"),
        shutil.which("chrome"),
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return str(candidate)
    return None


def launch_hud_window(url: str) -> subprocess.Popen[bytes] | None:
    """Open the HUD URL in a dedicated standalone app window."""
    browser = find_app_browser()
    if browser:
        profile_dir = Path(tempfile.gettempdir()) / "oscar_hud_profile"
        profile_dir.mkdir(parents=True, exist_ok=True)
        try:
            return subprocess.Popen(
                [
                    browser,
                    f"--app={url}",
                    f"--user-data-dir={profile_dir}",
                    "--window-size=1240,780",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--disable-extensions",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to launch app browser (%s); using default browser.", exc)

    webbrowser.open(url)
    return None


class JarvisHUD:
    """Controller for the local web HUD, SSE event stream, agent, and hands-free voice."""

    def __init__(
        self,
        settings: OscarSettings,
        agent_factory: Callable[
            [
                Callable[[str], None],
                Callable[[float], str | None],
                Callable[[str], None],
            ],
            OscarAgent,
        ],
        force_mock_llm: bool = False,
        speak_replies: bool = True,
        enable_hands_free: bool = True,
        open_browser: bool = True,
    ) -> None:
        self._settings = settings
        self._force_mock_llm = force_mock_llm
        self._speak_replies = speak_replies
        self._hands_free = enable_hands_free
        self._open_browser = open_browser

        self._broker = EventBroker()
        self._confirm_bridge = ConfirmationBridge()
        self._stop_event = threading.Event()
        self._mic_interrupt = threading.Event()
        self._turn_lock = threading.Lock()
        self._tts_lock = threading.Lock()
        self._partial_lock = threading.Lock()

        self._hud_state = HudState.STANDBY
        self._status_detail = "ONLINE"
        self._language = settings.voice.language
        self._mic_status = "HANDS-FREE READY" if enable_hands_free else "TEXT MODE"
        self._pending_confirm: str | None = None
        self._messages: list[dict[str, str]] = []
        self._agent_busy = False
        self._tts_speaking = False
        self._last_tts_end = 0.0
        self._last_level_emit = 0.0
        self._partial_running = False

        # Lazy-loaded voice engines
        self._audio_io: Any = None
        self._stt: Any = None
        self._tts: Any = None

        self._agent = agent_factory(
            self._worker_prompt_confirmation,
            self._worker_listen_confirmation,
            self._worker_on_timer,
        )

        self._record_chat(
            "SYSTEM",
            f"O.S.C.A.R. online ({self.mode_label()}). Speak naturally anytime or type below.",
        )
        if not settings.get_gemini_api_key() and not force_mock_llm:
            self._record_chat(
                "SYSTEM",
                "Note: No GEMINI_API_KEY found in .env — running in offline mode. Add your key to .env for full English, Hindi, Malayalam, and Tamil conversation.",
            )

        self._server: ThreadingHTTPServer | None = None
        self._browser_proc: subprocess.Popen[bytes] | None = None
        self._browser_started_at = 0.0
        self._port = 0
        self._url = ""

    @property
    def url(self) -> str:
        return self._url

    @property
    def agent(self) -> OscarAgent:
        return self._agent

    def mode_label(self) -> str:
        from oscar.llm.auto import AutoLLMProvider

        if self._force_mock_llm or self._settings.llm.provider == "mock":
            return "OFFLINE // MOCK MODE"

        llm = self._agent._llm  # noqa: SLF001
        if isinstance(llm, AutoLLMProvider):
            if llm.is_online:
                return f"ONLINE // {self._settings.llm.gemini_model}"
            return "OFFLINE // LOCAL MODE"

        return f"ONLINE // {self._settings.llm.gemini_model}"

    def start(self) -> None:
        """Start the background HTTP server and optional hands-free voice listener."""
        if self._server is None:
            self._server = self._create_http_server()
            self._port = int(self._server.server_address[1])
            self._url = f"http://127.0.0.1:{self._port}/"

        server_thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        server_thread.start()

        if self._hands_free:
            voice_thread = threading.Thread(target=self._hands_free_loop, daemon=True)
            voice_thread.start()
        if self._speak_replies:
            threading.Thread(target=self._prewarm_tts, daemon=True).start()

        if self._open_browser:
            self._browser_started_at = time.monotonic()
            self._browser_proc = launch_hud_window(self._url)

    def stop(self) -> None:
        """Shut down the HUD server and background voice threads cleanly."""
        if self._stop_event.is_set():
            return
        self._stop_event.set()
        self._mic_interrupt.set()
        self._confirm_bridge.submit_answer("no")
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:  # noqa: BLE001
                pass

    def run(self) -> int:
        """Start the HUD and block until stopped, user says goodbye, or window closes."""
        self.start()
        logger.info("OSCAR HUD running at %s", self._url)
        try:
            while not self._stop_event.is_set():
                if (
                    self._browser_proc is not None
                    and self._browser_proc.poll() is not None
                    and (time.monotonic() - self._browser_started_at) > 2.5
                ):
                    logger.info("HUD window closed by user; shutting down.")
                    break
                time.sleep(0.25)
        except KeyboardInterrupt:
            logger.info("OSCAR HUD interrupted by Ctrl+C.")
        finally:
            self.stop()
        return 0

    # ---- Public state & command handlers (used by HTTP routes and tests) ----

    def get_snapshot(self) -> dict[str, Any]:
        """Return the complete current HUD state for initial page load / tests."""
        return {
            "mode_label": self.mode_label(),
            "allow_high_risk": self._settings.safety.allow_high_risk,
            "hands_free": self._hands_free,
            "speak_replies": self._speak_replies,
            "language": self._language,
            "mic_status": self._mic_status,
            "hud_state": self._hud_state.value,
            "status_detail": self._status_detail,
            "pending_confirm": self._pending_confirm,
            "messages": list(self._messages[-60:]),
            "home_state": self._read_home_state(),
            "mqtt_line": self._format_mqtt_line(),
            "audit": self._read_recent_audit(),
        }

    def handle_text_command(self, text: str) -> None:
        """Accept typed user input from the HUD."""
        cleaned = text.strip()
        if not cleaned:
            return

        if self._confirm_bridge.submit_answer(cleaned):
            self._record_chat("USER", cleaned)
            self._pending_confirm = None
            self._broker.publish({"type": "confirm_hide"})
            return

        if self._agent_busy:
            self._record_chat("SYSTEM", "Please wait for the current request to complete.")
            return

        self._record_chat("USER", cleaned)
        self._agent_busy = True
        self._mic_interrupt.set()
        threading.Thread(
            target=self._execute_turn,
            args=(cleaned, None, None),
            daemon=True,
        ).start()

    def handle_toggle(self, key: str) -> dict[str, Any]:
        """Toggle ``hands_free`` or ``speak_replies``."""
        if key == "hands_free":
            self._hands_free = not self._hands_free
            if not self._hands_free:
                self._mic_interrupt.set()
                self._mic_status = "MIC MUTED"
                self._set_state(HudState.STANDBY, "TEXT MODE")
            else:
                self._mic_interrupt.clear()
                self._mic_status = "HANDS-FREE READY"
                threading.Thread(target=self._hands_free_loop, daemon=True).start()
        elif key == "speak_replies":
            self._speak_replies = not self._speak_replies
        elif key == "language":
            cycle = ("auto", "en", "hi", "ml", "ta")
            idx = cycle.index(self._language) if self._language in cycle else 0
            self._language = cycle[(idx + 1) % len(cycle)]
            if self._stt is not None:
                self._stt.set_language(self._language)

        payload = {
            "type": "toggles",
            "hands_free": self._hands_free,
            "speak_replies": self._speak_replies,
            "language": self._language,
            "mic_status": self._mic_status,
        }
        self._broker.publish(payload)
        return payload

    def handle_stop(self) -> None:
        """Cancel pending confirmations or active timers."""
        if self._confirm_bridge.submit_answer("no"):
            self._pending_confirm = None
            self._broker.publish({"type": "confirm_hide"})
            self._record_chat("USER", "stop (cancelled)")
            return
        if not self._agent_busy:
            self._record_chat("USER", "stop")
            threading.Thread(
                target=self._execute_turn,
                args=("stop", None, None),
                daemon=True,
            ).start()

    # ---- Hands-free continuous voice loop ----

    def _ensure_voice_input(self) -> tuple[Any, Any]:
        if self._audio_io is None:
            from oscar.voice.audio_io import AudioIO

            self._audio_io = AudioIO(
                sample_rate=self._settings.voice.sample_rate,
                silence_timeout_seconds=self._settings.voice.silence_timeout_seconds,
            )
        if self._stt is None:
            from oscar.voice.stt import create_stt_engine

            self._set_state(HudState.THINKING, "LOADING SPEECH ENGINE...")
            self._stt = create_stt_engine(
                self._settings.voice,
                api_key="" if self._force_mock_llm else self._settings.get_gemini_api_key(),
                gemini_model=self._settings.llm.gemini_model,
            )
            self._stt.set_language(self._language)
        return self._audio_io, self._stt

    def _hands_free_loop(self) -> None:
        try:
            audio_io, stt = self._ensure_voice_input()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Hands-free voice initialization unavailable: %s", exc)
            self._hands_free = False
            self._mic_status = "MIC UNAVAILABLE"
            self._broker.publish(
                {
                    "type": "toggles",
                    "hands_free": False,
                    "speak_replies": self._speak_replies,
                    "mic_status": self._mic_status,
                }
            )
            self._record_chat("SYSTEM", f"Microphone unavailable ({exc}). Text input remains active.")
            self._set_state(HudState.STANDBY, "TEXT MODE")
            return

        self._set_state(HudState.STANDBY, "HANDS-FREE LISTENING")

        while not self._stop_event.is_set() and self._hands_free:
            # Pause capture while processing, confirming, or speaking (echo suppression).
            if (
                self._agent_busy
                or self._tts_speaking
                or self._confirm_bridge.is_pending
                or (time.monotonic() - self._last_tts_end) < 0.30
            ):
                time.sleep(0.08)
                continue

            self._mic_interrupt.clear()
            self._set_state(HudState.LISTENING, "LISTENING (HANDS-FREE)")
            self._broker.publish({"type": "partial", "text": "", "final": False})

            try:
                capture = audio_io.record_until_silence(
                    initial_wait_seconds=None,
                    max_record_seconds=15.0,
                    on_level=self._on_audio_level,
                    on_speech_chunk=lambda buf: self._spawn_partial_stt(stt, buf, audio_io.sample_rate),
                    stop_event=self._mic_interrupt,
                )
            except AudioIOError as exc:
                logger.warning("Audio input stopped: %s", exc)
                self._hands_free = False
                self._mic_status = "MIC UNAVAILABLE"
                self._broker.publish(
                    {
                        "type": "toggles",
                        "hands_free": False,
                        "speak_replies": self._speak_replies,
                        "mic_status": self._mic_status,
                    }
                )
                self._record_chat("SYSTEM", str(exc))
                self._set_state(HudState.STANDBY, "TEXT MODE")
                return

            if self._stop_event.is_set() or not self._hands_free or not capture.has_speech:
                continue

            self._set_state(HudState.THINKING, "TRANSCRIBING...")
            t_stt = time.perf_counter()
            try:
                transcript = stt.transcribe(capture.audio, capture.sample_rate)
            except VoiceError as exc:
                logger.warning("STT error: %s", exc)
                continue
            stt_seconds = time.perf_counter() - t_stt

            if not transcript:
                continue

            self._broker.publish({"type": "partial", "text": transcript, "final": True})
            self._record_chat("USER", transcript)
            self._execute_turn(transcript, stt_seconds, capture.speech_end_time)

    def _on_audio_level(self, level: float) -> None:
        now = time.monotonic()
        if (now - self._last_level_emit) < 0.055:
            return
        self._last_level_emit = now
        self._broker.publish({"type": "level", "level": round(level, 3)})

    def _spawn_partial_stt(self, stt: Any, audio: Any, sample_rate: int) -> None:
        """Run a non-blocking partial transcription snapshot while the user is speaking."""
        with self._partial_lock:
            if self._partial_running:
                return
            self._partial_running = True

        def _run() -> None:
            try:
                if hasattr(stt, "transcribe_partial"):
                    text = stt.transcribe_partial(audio, sample_rate)
                else:
                    text = stt.transcribe(audio, sample_rate)
                if text:
                    self._broker.publish({"type": "partial", "text": text, "final": False})
            except Exception:  # noqa: BLE001
                pass
            finally:
                with self._partial_lock:
                    self._partial_running = False

        threading.Thread(target=_run, daemon=True).start()

    # ---- Turn execution & safety confirmation ----

    def _execute_turn(
        self,
        user_text: str,
        stt_seconds: float | None,
        speech_end_time: float | None,
    ) -> None:
        with self._turn_lock:
            self._agent_busy = True
            self._set_state(HudState.THINKING, "PROCESSING...")
            t0 = speech_end_time or time.perf_counter()

            result: AgentTurnResult = self._agent.handle_input(user_text)
            e2e_before_tts = time.perf_counter() - t0

            self._pending_confirm = None
            self._broker.publish({"type": "confirm_hide"})
            self._broker.publish({"type": "mode", "mode_label": self.mode_label()})
            self._record_chat("OSCAR", result.reply)
            self._broker.publish(
                {
                    "type": "home",
                    "devices": self._read_home_state(),
                    "mqtt_line": self._format_mqtt_line(),
                }
            )
            self._broker.publish({"type": "audit", "entries": self._read_recent_audit()})

            tts_seconds = self._maybe_speak(result.reply)

            self._broker.publish(
                {
                    "type": "latency",
                    "stt": stt_seconds,
                    "llm": result.llm_seconds,
                    "tool": result.tool_seconds,
                    "tts": tts_seconds,
                    "e2e": e2e_before_tts,
                }
            )
            self._agent_busy = False
            self._set_state(
                HudState.LISTENING if self._hands_free else HudState.STANDBY,
                "HANDS-FREE LISTENING" if self._hands_free else "ONLINE",
            )

            if result.should_exit:
                threading.Timer(0.8, self.stop).start()

    def _worker_prompt_confirmation(self, question: str) -> None:
        self._confirm_bridge.begin_wait()
        self._pending_confirm = question
        self._set_state(HudState.CONFIRMING, "CONFIRMATION REQUIRED")
        self._record_chat("SYSTEM", question)
        self._broker.publish({"type": "confirm_show", "question": question})
        self._maybe_speak(question)

        # In hands-free mode, also listen on the mic so the user can just say "yes" or "no".
        if self._hands_free and self._audio_io is not None and self._stt is not None:
            threading.Thread(
                target=self._voice_confirm_listener,
                args=(self._settings.safety.confirmation_timeout_seconds,),
                daemon=True,
            ).start()

    def _voice_confirm_listener(self, timeout_seconds: float) -> None:
        try:
            capture = self._audio_io.record_until_silence(
                initial_wait_seconds=timeout_seconds,
                max_record_seconds=max(4.0, timeout_seconds),
                on_level=self._on_audio_level,
                stop_event=self._stop_event,
            )
            if not capture.has_speech or not self._confirm_bridge.is_pending:
                return
            spoken = self._stt.transcribe(capture.audio, capture.sample_rate)
            if spoken and self._confirm_bridge.submit_answer(spoken):
                self._record_chat("USER", spoken)
                self._pending_confirm = None
                self._broker.publish({"type": "confirm_hide"})
        except Exception:  # noqa: BLE001
            pass

    def _worker_listen_confirmation(self, timeout_seconds: float) -> str | None:
        return self._confirm_bridge.wait_for_answer(timeout_seconds)

    def _worker_on_timer(self, message: str) -> None:
        self._record_chat("TIMER", message)
        self._maybe_speak(message)

    def _prewarm_tts(self) -> None:
        """Load the Piper/pyttsx3 TTS model in the background so the first reply is instant."""
        try:
            with self._tts_lock:
                if self._tts is None:
                    from oscar.voice.tts import create_tts_engine

                    self._tts = create_tts_engine(self._settings.voice, audio_io=self._audio_io)
        except Exception as exc:  # noqa: BLE001
            logger.debug("TTS prewarm skipped: %s", exc)

    def _maybe_speak(self, text: str) -> float:
        if not self._speak_replies or not text.strip():
            return 0.0
        self._tts_speaking = True
        self._set_state(HudState.SPEAKING, "SPEAKING...")
        t0 = time.perf_counter()
        try:
            with self._tts_lock:
                if self._tts is None:
                    from oscar.voice.tts import create_tts_engine

                    self._tts = create_tts_engine(self._settings.voice, audio_io=self._audio_io)
                logger.info("TTS speaking (%s): %s", self._tts.engine_name, text)
                self._tts.speak(text)
        except Exception as exc:  # noqa: BLE001
            logger.exception("HUD TTS playback failed: %s", exc)
        finally:
            self._last_tts_end = time.monotonic()
            self._tts_speaking = False
        return time.perf_counter() - t0

    # ---- Helpers ----

    def _set_state(self, state: HudState, detail: str) -> None:
        self._hud_state = state
        self._status_detail = detail
        self._broker.publish({"type": "state", "state": state.value, "detail": detail})

    def _record_chat(self, role: str, text: str) -> None:
        self._messages.append({"role": role, "text": text})
        self._broker.publish({"type": "chat", "role": role, "text": text})

    def _read_home_state(self) -> dict[str, str]:
        home = self._agent._registry.get("mock_home_control")  # noqa: SLF001
        if isinstance(home, MockHomeTool):
            return home.get_state()
        return {}

    def _format_mqtt_line(self) -> str:
        state = self._read_home_state()
        if not state:
            return "oscar/home/<device>/set (idle)"
        return "SIMULATED STATE: " + ", ".join(f"{k}={v}" for k, v in state.items())

    def _read_recent_audit(self) -> list[dict[str, Any]]:
        path = Path(self._settings.safety.audit_log_path)
        if not path.exists():
            return []
        entries: list[dict[str, Any]] = []
        for raw in reversed(path.read_text(encoding="utf-8").splitlines()[-12:]):
            try:
                entries.append(json.loads(raw))
            except json.JSONDecodeError:
                continue
        return entries

    # ---- Embedded HTTP + SSE Server ----

    def _create_http_server(self) -> ThreadingHTTPServer:
        hud = self

        class HudRequestHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                logger.debug("HUD HTTP: " + format, *args)

            def _send_json(self, code: int, data: Any) -> None:
                body = json.dumps(data, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    return {}
                raw = self.rfile.read(length).decode("utf-8")
                return json.loads(raw)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/" or self.path.startswith("/index.html"):
                    html = HUD_HTML_PATH.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                    return

                if self.path == "/api/state":
                    self._send_json(HTTPStatus.OK, hud.get_snapshot())
                    return

                if self.path == "/events":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()

                    q = hud._broker.subscribe()
                    try:
                        while not hud._stop_event.is_set():
                            try:
                                chunk = q.get(timeout=0.5)
                                self.wfile.write(chunk.encode("utf-8"))
                                self.wfile.flush()
                            except queue.Empty:
                                self.wfile.write(b": keepalive\n\n")
                                self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    finally:
                        hud._broker.unsubscribe(q)
                    return

                self.send_error(HTTPStatus.NOT_FOUND)

            def do_POST(self) -> None:  # noqa: N802
                if self.path == "/api/send":
                    body = self._read_json()
                    hud.handle_text_command(str(body.get("text", "")))
                    self._send_json(HTTPStatus.OK, {"ok": True})
                    return

                if self.path == "/api/confirm":
                    body = self._read_json()
                    ans = str(body.get("answer", "no"))
                    hud._confirm_bridge.submit_answer(ans)
                    hud._pending_confirm = None
                    hud._record_chat("USER", ans)
                    hud._broker.publish({"type": "confirm_hide"})
                    self._send_json(HTTPStatus.OK, {"ok": True})
                    return

                if self.path == "/api/toggle":
                    body = self._read_json()
                    res = hud.handle_toggle(str(body.get("key", "")))
                    self._send_json(HTTPStatus.OK, res)
                    return

                if self.path == "/api/stop":
                    hud.handle_stop()
                    self._send_json(HTTPStatus.OK, {"ok": True})
                    return

                self.send_error(HTTPStatus.NOT_FOUND)

        return ThreadingHTTPServer(("127.0.0.1", 0), HudRequestHandler)
