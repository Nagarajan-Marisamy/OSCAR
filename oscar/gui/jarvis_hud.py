"""Jarvis-inspired futuristic HUD GUI for OSCAR built on standard-library tkinter.

Architecture notes (for easy viva explanation):
- Runs tkinter on the main thread and executes LLM/tool/voice operations in a
  background daemon worker thread so the animated arc-reactor HUD never freezes.
- Uses a thread-safe ``queue.Queue`` for worker -> UI updates and a
  ``threading.Event`` for fail-closed yes/no safety confirmations.
- Lazily initializes STT/TTS/AudioIO on first use so the GUI opens instantly.
"""

from __future__ import annotations

import json
import logging
import math
import queue
import threading
import time
import tkinter as tk
from enum import Enum
from pathlib import Path
from tkinter import scrolledtext
from typing import Any, Callable

from oscar.config.settings import OscarSettings
from oscar.core.agent import AgentTurnResult, OscarAgent
from oscar.tools.home_mock import MockHomeTool

logger = logging.getLogger(__name__)

# Sci-fi HUD color palette
BG_DARK = "#050A12"
BG_PANEL = "#0B1524"
BG_PANEL_ALT = "#0F1E33"
BORDER_CYAN = "#124E66"
ACCENT_CYAN = "#00E5FF"
ACCENT_TEAL = "#00B8D4"
ACCENT_AMBER = "#FFB300"
ACCENT_GREEN = "#00E676"
ACCENT_RED = "#FF5252"
TEXT_PRIMARY = "#E0F7FA"
TEXT_MUTED = "#6D8EA0"


class HudState(str, Enum):
    """Visual state displayed by the central Jarvis arc-reactor core."""

    STANDBY = "STANDBY"
    LISTENING = "LISTENING"
    THINKING = "THINKING"
    CONFIRMING = "CONFIRMATION REQUIRED"
    SPEAKING = "SPEAKING"
    ERROR = "ALERT"


STATE_COLORS = {
    HudState.STANDBY: ACCENT_CYAN,
    HudState.LISTENING: ACCENT_GREEN,
    HudState.THINKING: "#40C4FF",
    HudState.CONFIRMING: ACCENT_AMBER,
    HudState.SPEAKING: ACCENT_CYAN,
    HudState.ERROR: ACCENT_RED,
}


class ConfirmationBridge:
    """Thread-safe bridge connecting ``ConfirmationHandler`` to the GUI buttons/input."""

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
        """Supply a user confirmation answer from a button click or text input."""
        with self._lock:
            if not self._pending:
                return False
            self._answer = text
            self._pending = False
            self._event.set()
            return True

    def wait_for_answer(self, timeout_seconds: float) -> str | None:
        """Block the worker thread until the user answers or timeout expires."""
        got_signal = self._event.wait(timeout=timeout_seconds)
        with self._lock:
            self._pending = False
            answer = self._answer
            self._answer = None
        if not got_signal:
            raise TimeoutError("Confirmation timed out in HUD.")
        return answer


class JarvisHUD:
    """Main Tkinter HUD window for OSCAR."""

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
        speak_replies: bool = False,
    ) -> None:
        self._settings = settings
        self._force_mock_llm = force_mock_llm
        self._ui_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._confirm_bridge = ConfirmationBridge()
        self._state = HudState.STANDBY
        self._angle = 0.0
        self._pulse_phase = 0.0
        self._busy = False
        self._closed = False

        # Lazy-loaded voice components (initialized only when needed).
        self._audio_io: Any = None
        self._stt: Any = None
        self._tts: Any = None
        self._tts_lock = threading.Lock()

        self._root = tk.Tk()
        self._root.title("O.S.C.A.R. // Tactical Voice & Automation HUD")
        self._root.geometry("1120x720")
        self._root.minsize(920, 620)
        self._root.configure(bg=BG_DARK)
        self._root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._speak_var = tk.BooleanVar(value=speak_replies)
        self._status_var = tk.StringVar(value="SYSTEM ONLINE // STANDBY")
        self._latency_var = tk.StringVar(
            value="STT: --  |  LLM: --  |  TOOL: --  |  TTS: --  |  E2E: --"
        )
        self._confirm_prompt_var = tk.StringVar(value="")

        self._build_layout()

        self._agent = agent_factory(
            self._worker_prompt_confirmation,
            self._worker_listen_confirmation,
            self._worker_on_timer,
        )

        self._refresh_home_cards()
        self._refresh_audit_panel()
        self._append_chat(
            "SYSTEM",
            f"O.S.C.A.R. initialized ({self._mode_label()}). Type a command or press MIC (PTT).",
        )

        self._root.after(40, self._poll_ui_queue)
        self._root.after(45, self._animate_hud)

    def _mode_label(self) -> str:
        if self._force_mock_llm or self._settings.llm.provider == "mock":
            return "MOCK LLM // OFFLINE"
        return f"GEMINI // {self._settings.llm.gemini_model}"

    def run(self) -> int:
        """Start the Tkinter main event loop."""
        self._root.mainloop()
        return 0

    def _build_layout(self) -> None:
        # Top telemetry header
        header = tk.Frame(self._root, bg=BG_PANEL, height=54, highlightthickness=1, highlightbackground=BORDER_CYAN)
        header.pack(fill=tk.X, padx=12, pady=(10, 6))
        header.pack_propagate(False)

        tk.Label(
            header,
            text="O.S.C.A.R.  //  J.A.R.V.I.S. INTERFACE",
            font=("Consolas", 14, "bold"),
            fg=ACCENT_CYAN,
            bg=BG_PANEL,
        ).pack(side=tk.LEFT, padx=14)

        tk.Label(
            header,
            text=self._mode_label(),
            font=("Consolas", 10, "bold"),
            fg=ACCENT_GREEN if "MOCK" not in self._mode_label() else ACCENT_AMBER,
            bg=BG_PANEL_ALT,
            padx=10,
            pady=4,
        ).pack(side=tk.LEFT, padx=10)

        tk.Checkbutton(
            header,
            text="VOICE REPLY (TTS)",
            variable=self._speak_var,
            font=("Consolas", 10, "bold"),
            fg=TEXT_PRIMARY,
            bg=BG_PANEL,
            selectcolor=BG_PANEL_ALT,
            activebackground=BG_PANEL,
            activeforeground=ACCENT_CYAN,
            cursor="hand2",
        ).pack(side=tk.RIGHT, padx=14)

        tk.Label(
            header,
            textvariable=self._status_var,
            font=("Consolas", 10, "bold"),
            fg=ACCENT_CYAN,
            bg=BG_PANEL,
        ).pack(side=tk.RIGHT, padx=14)

        # Main 3-column body
        body = tk.Frame(self._root, bg=BG_DARK)
        body.pack(fill=tk.BOTH, expand=True, padx=12, pady=4)
        body.columnconfigure(0, weight=3, minsize=250)
        body.columnconfigure(1, weight=5, minsize=380)
        body.columnconfigure(2, weight=4, minsize=290)
        body.rowconfigure(0, weight=1)

        # Left column: Arc-reactor core + Simulated Smart Home telemetry
        left_col = tk.Frame(body, bg=BG_DARK)
        left_col.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        left_col.rowconfigure(0, weight=3)
        left_col.rowconfigure(1, weight=2)
        left_col.columnconfigure(0, weight=1)

        core_frame = tk.Frame(
            left_col, bg=BG_PANEL, highlightthickness=1, highlightbackground=BORDER_CYAN
        )
        core_frame.grid(row=0, column=0, sticky="nsew", pady=(0, 8))
        tk.Label(
            core_frame,
            text="CORE TELEMETRY",
            font=("Consolas", 10, "bold"),
            fg=TEXT_MUTED,
            bg=BG_PANEL,
        ).pack(anchor="w", padx=12, pady=(8, 0))

        self._canvas = tk.Canvas(core_frame, bg=BG_PANEL, highlightthickness=0, width=260, height=250)
        self._canvas.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        home_frame = tk.Frame(
            left_col, bg=BG_PANEL, highlightthickness=1, highlightbackground=BORDER_CYAN
        )
        home_frame.grid(row=1, column=0, sticky="nsew")
        tk.Label(
            home_frame,
            text="HOME AUTOMATION (MOCK MQTT)",
            font=("Consolas", 10, "bold"),
            fg=TEXT_MUTED,
            bg=BG_PANEL,
        ).pack(anchor="w", padx=12, pady=(8, 6))

        cards_row = tk.Frame(home_frame, bg=BG_PANEL)
        cards_row.pack(fill=tk.X, padx=12, pady=4)
        cards_row.columnconfigure(0, weight=1)
        cards_row.columnconfigure(1, weight=1)

        self._light_badge = self._create_device_card(cards_row, "LIGHT", 0)
        self._fan_badge = self._create_device_card(cards_row, "FAN", 1)

        self._mqtt_label = tk.Label(
            home_frame,
            text="TOPIC: oscar/home/<device>/set (idle)",
            font=("Consolas", 9),
            fg=TEXT_MUTED,
            bg=BG_PANEL,
            wraplength=250,
            justify=tk.LEFT,
        )
        self._mqtt_label.pack(anchor="w", padx=12, pady=(8, 10))

        # Center column: Conversation feed + confirmation banner + input bar
        center_col = tk.Frame(
            body, bg=BG_PANEL, highlightthickness=1, highlightbackground=BORDER_CYAN
        )
        center_col.grid(row=0, column=1, sticky="nsew", padx=4)
        center_col.rowconfigure(1, weight=1)
        center_col.columnconfigure(0, weight=1)

        tk.Label(
            center_col,
            text="COMMAND & RESPONSE STREAM",
            font=("Consolas", 10, "bold"),
            fg=TEXT_MUTED,
            bg=BG_PANEL,
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(8, 4))

        self._chat_box = scrolledtext.ScrolledText(
            center_col,
            wrap=tk.WORD,
            font=("Consolas", 10),
            bg="#07101C",
            fg=TEXT_PRIMARY,
            insertbackground=ACCENT_CYAN,
            relief=tk.FLAT,
            padx=10,
            pady=10,
            state=tk.DISABLED,
        )
        self._chat_box.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 8))
        self._chat_box.tag_configure("USER", foreground="#80D8FF", font=("Consolas", 10, "bold"))
        self._chat_box.tag_configure("OSCAR", foreground=ACCENT_CYAN)
        self._chat_box.tag_configure("SYSTEM", foreground=TEXT_MUTED)
        self._chat_box.tag_configure("CONFIRM", foreground=ACCENT_AMBER, font=("Consolas", 10, "bold"))
        self._chat_box.tag_configure("TIMER", foreground=ACCENT_GREEN, font=("Consolas", 10, "bold"))

        # Amber confirmation banner (shown only when MEDIUM/HIGH tool confirmation is pending)
        self._confirm_banner = tk.Frame(
            center_col,
            bg="#261A04",
            highlightthickness=1,
            highlightbackground=ACCENT_AMBER,
        )
        tk.Label(
            self._confirm_banner,
            textvariable=self._confirm_prompt_var,
            font=("Consolas", 10, "bold"),
            fg=ACCENT_AMBER,
            bg="#261A04",
        ).pack(side=tk.LEFT, padx=10, pady=8)

        tk.Button(
            self._confirm_banner,
            text="DENY (NO)",
            font=("Consolas", 9, "bold"),
            bg="#3D1010",
            fg=ACCENT_RED,
            activebackground=ACCENT_RED,
            activeforeground=BG_DARK,
            relief=tk.FLAT,
            padx=10,
            pady=4,
            cursor="hand2",
            command=lambda: self._handle_confirm_click("no"),
        ).pack(side=tk.RIGHT, padx=(4, 10), pady=6)

        tk.Button(
            self._confirm_banner,
            text="APPROVE (YES)",
            font=("Consolas", 9, "bold"),
            bg="#0A331C",
            fg=ACCENT_GREEN,
            activebackground=ACCENT_GREEN,
            activeforeground=BG_DARK,
            relief=tk.FLAT,
            padx=10,
            pady=4,
            cursor="hand2",
            command=lambda: self._handle_confirm_click("yes"),
        ).pack(side=tk.RIGHT, padx=4, pady=6)

        # Command input bar
        input_bar = tk.Frame(center_col, bg=BG_PANEL)
        input_bar.grid(row=3, column=0, sticky="ew", padx=10, pady=(0, 10))
        input_bar.columnconfigure(0, weight=1)

        self._entry = tk.Entry(
            input_bar,
            font=("Consolas", 11),
            bg=BG_PANEL_ALT,
            fg=TEXT_PRIMARY,
            insertbackground=ACCENT_CYAN,
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground=BORDER_CYAN,
        )
        self._entry.grid(row=0, column=0, sticky="ew", ipady=7, padx=(0, 6))
        self._entry.bind("<Return>", self._on_send_text)
        self._entry.focus_set()

        self._send_btn = tk.Button(
            input_bar,
            text="SEND",
            font=("Consolas", 10, "bold"),
            bg=ACCENT_CYAN,
            fg=BG_DARK,
            activebackground=ACCENT_TEAL,
            relief=tk.FLAT,
            padx=12,
            pady=6,
            cursor="hand2",
            command=self._on_send_text,
        )
        self._send_btn.grid(row=0, column=1, padx=3)

        self._mic_btn = tk.Button(
            input_bar,
            text="MIC (PTT)",
            font=("Consolas", 10, "bold"),
            bg=BG_PANEL_ALT,
            fg=ACCENT_GREEN,
            activebackground=ACCENT_GREEN,
            activeforeground=BG_DARK,
            highlightthickness=1,
            highlightbackground=ACCENT_GREEN,
            relief=tk.FLAT,
            padx=10,
            pady=5,
            cursor="hand2",
            command=self._on_mic_click,
        )
        self._mic_btn.grid(row=0, column=2, padx=3)

        tk.Button(
            input_bar,
            text="STOP",
            font=("Consolas", 10, "bold"),
            bg=BG_PANEL_ALT,
            fg=ACCENT_RED,
            activebackground=ACCENT_RED,
            activeforeground=BG_DARK,
            highlightthickness=1,
            highlightbackground=ACCENT_RED,
            relief=tk.FLAT,
            padx=10,
            pady=5,
            cursor="hand2",
            command=self._on_stop_click,
        ).grid(row=0, column=3, padx=(3, 0))

        # Right column: Security policy & live audit feed
        right_col = tk.Frame(
            body, bg=BG_PANEL, highlightthickness=1, highlightbackground=BORDER_CYAN
        )
        right_col.grid(row=0, column=2, sticky="nsew", padx=(8, 0))
        right_col.rowconfigure(2, weight=1)
        right_col.columnconfigure(0, weight=1)

        tk.Label(
            right_col,
            text="SECURITY & AUDIT LOG",
            font=("Consolas", 10, "bold"),
            fg=TEXT_MUTED,
            bg=BG_PANEL,
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(8, 4))

        policy_box = tk.Frame(right_col, bg=BG_PANEL_ALT, padx=10, pady=8)
        policy_box.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 8))
        high_status = "ENABLED + CONFIRM" if self._settings.safety.allow_high_risk else "DISABLED"
        tk.Label(
            policy_box,
            text=(
                "LOW Risk    : AUTO ALLOW\n"
                "MEDIUM Risk : YES/NO CONFIRM\n"
                f"HIGH Risk   : {high_status}\n"
                "Untrusted   : [UNTRUSTED_DATA] SANDBOX"
            ),
            font=("Consolas", 9),
            fg=TEXT_PRIMARY,
            bg=BG_PANEL_ALT,
            justify=tk.LEFT,
        ).pack(anchor="w")

        self._audit_box = scrolledtext.ScrolledText(
            right_col,
            wrap=tk.WORD,
            font=("Consolas", 9),
            bg="#07101C",
            fg=TEXT_PRIMARY,
            relief=tk.FLAT,
            padx=8,
            pady=8,
            state=tk.DISABLED,
        )
        self._audit_box.grid(row=2, column=0, sticky="nsew", padx=10, pady=(0, 10))
        self._audit_box.tag_configure("ALLOW", foreground=ACCENT_GREEN)
        self._audit_box.tag_configure("BLOCK", foreground=ACCENT_RED)
        self._audit_box.tag_configure("META", foreground=TEXT_MUTED)

        # Bottom latency bar
        footer = tk.Frame(
            self._root, bg=BG_PANEL, height=34, highlightthickness=1, highlightbackground=BORDER_CYAN
        )
        footer.pack(fill=tk.X, padx=12, pady=(4, 10))
        footer.pack_propagate(False)
        tk.Label(
            footer,
            textvariable=self._latency_var,
            font=("Consolas", 9, "bold"),
            fg=TEXT_MUTED,
            bg=BG_PANEL,
        ).pack(side=tk.LEFT, padx=14)

    def _create_device_card(self, parent: tk.Frame, label: str, col: int) -> tk.Label:
        card = tk.Frame(
            parent, bg=BG_PANEL_ALT, highlightthickness=1, highlightbackground=BORDER_CYAN
        )
        card.grid(row=0, column=col, sticky="ew", padx=4)
        tk.Label(
            card,
            text=label,
            font=("Consolas", 10, "bold"),
            fg=TEXT_PRIMARY,
            bg=BG_PANEL_ALT,
        ).pack(pady=(6, 2))
        badge = tk.Label(
            card,
            text="OFF",
            font=("Consolas", 11, "bold"),
            fg=TEXT_MUTED,
            bg=BG_PANEL_ALT,
        )
        badge.pack(pady=(0, 8))
        return badge

    # ---- Event handlers ----

    def _on_send_text(self, _event: Any = None) -> None:
        text = self._entry.get().strip()
        if not text:
            return
        self._entry.delete(0, tk.END)

        # If a tool confirmation is waiting, route typed input ("yes"/"no") straight to it.
        if self._confirm_bridge.submit_answer(text):
            self._append_chat("USER", text)
            self._hide_confirm_banner()
            return

        if self._busy:
            self._append_chat("SYSTEM", "Please wait for the current request to finish.")
            return

        self._append_chat("USER", text)
        self._start_text_turn(text)

    def _on_stop_click(self) -> None:
        if self._confirm_bridge.submit_answer("no"):
            self._append_chat("USER", "no (cancelled)")
            self._hide_confirm_banner()
            return
        if not self._busy:
            self._append_chat("USER", "stop")
            self._start_text_turn("stop")

    def _handle_confirm_click(self, answer: str) -> None:
        if self._confirm_bridge.submit_answer(answer):
            self._append_chat("USER", answer)
            self._hide_confirm_banner()

    def _on_mic_click(self) -> None:
        if self._busy:
            return
        self._busy = True
        self._set_state(HudState.LISTENING, "LISTENING FOR SPEECH...")
        thread = threading.Thread(target=self._voice_turn_worker, daemon=True)
        thread.start()

    def _start_text_turn(self, text: str) -> None:
        self._busy = True
        self._set_state(HudState.THINKING, "PROCESSING COMMAND...")
        thread = threading.Thread(target=self._text_turn_worker, args=(text,), daemon=True)
        thread.start()

    # ---- Background worker methods (never touch tkinter directly!) ----

    def _text_turn_worker(self, text: str) -> None:
        t0 = time.perf_counter()
        result = self._agent.handle_input(text)
        tts_seconds = self._maybe_speak(result.reply)
        e2e_seconds = time.perf_counter() - t0 - tts_seconds
        self._ui_queue.put(
            (
                "turn_complete",
                {
                    "result": result,
                    "stt_seconds": None,
                    "tts_seconds": tts_seconds,
                    "e2e_seconds": e2e_seconds,
                },
            )
        )

    def _voice_turn_worker(self) -> None:
        try:
            audio_io, stt = self._ensure_voice_input()
            capture = audio_io.record_until_silence()
            if not capture.has_speech:
                msg = "I didn't catch that, please say it again."
                self._maybe_speak(msg)
                self._ui_queue.put(("voice_empty", msg))
                return

            self._ui_queue.put(("state", (HudState.THINKING, "TRANSCRIBING SPEECH...")))
            t_stt = time.perf_counter()
            transcript = stt.transcribe(capture.audio, capture.sample_rate)
            stt_seconds = time.perf_counter() - t_stt

            if not transcript:
                msg = "I didn't catch that, please say it again."
                self._maybe_speak(msg)
                self._ui_queue.put(("voice_empty", msg))
                return

            self._ui_queue.put(("append_chat", ("USER", transcript)))
            self._ui_queue.put(("state", (HudState.THINKING, "CALLING AGENT...")))

            result = self._agent.handle_input(transcript)
            e2e_seconds = time.perf_counter() - capture.speech_end_time
            tts_seconds = self._maybe_speak(result.reply)

            self._ui_queue.put(
                (
                    "turn_complete",
                    {
                        "result": result,
                        "stt_seconds": stt_seconds,
                        "tts_seconds": tts_seconds,
                        "e2e_seconds": e2e_seconds,
                    },
                )
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Voice turn failed inside HUD.")
            self._ui_queue.put(("error", f"Voice error: {exc}"))

    def _worker_prompt_confirmation(self, question: str) -> None:
        self._confirm_bridge.begin_wait()
        self._ui_queue.put(("confirm_prompt", question))
        self._maybe_speak(question)

    def _worker_listen_confirmation(self, timeout_seconds: float) -> str | None:
        return self._confirm_bridge.wait_for_answer(timeout_seconds)

    def _worker_on_timer(self, message: str) -> None:
        self._ui_queue.put(("timer_alert", message))
        self._maybe_speak(message)

    def _ensure_voice_input(self) -> tuple[Any, Any]:
        if self._audio_io is None:
            from oscar.voice.audio_io import AudioIO

            self._audio_io = AudioIO(
                sample_rate=self._settings.voice.sample_rate,
                silence_timeout_seconds=self._settings.voice.silence_timeout_seconds,
            )
        if self._stt is None:
            from oscar.voice.stt import create_stt_engine

            self._stt = create_stt_engine(self._settings.voice)
        return self._audio_io, self._stt

    def _maybe_speak(self, text: str) -> float:
        if not self._speak_var.get() or not text.strip():
            return 0.0
        self._ui_queue.put(("state", (HudState.SPEAKING, "SPEAKING RESPONSE...")))
        t0 = time.perf_counter()
        try:
            with self._tts_lock:
                if self._tts is None:
                    from oscar.voice.tts import create_tts_engine

                    self._tts = create_tts_engine(self._settings.voice, audio_io=self._audio_io)
                self._tts.speak(text)
        except Exception as exc:  # noqa: BLE001
            logger.warning("HUD TTS playback failed: %s", exc)
        return time.perf_counter() - t0

    # ---- UI queue polling & visual updates (main thread) ----

    def _poll_ui_queue(self) -> None:
        if self._closed:
            return
        while True:
            try:
                kind, payload = self._ui_queue.get_nowait()
            except queue.Empty:
                break

            if kind == "state":
                state, msg = payload
                self._set_state(state, msg)
            elif kind == "append_chat":
                speaker, msg = payload
                self._append_chat(speaker, msg)
            elif kind == "confirm_prompt":
                self._set_state(HudState.CONFIRMING, "AWAITING YES / NO CONFIRMATION")
                self._append_chat("CONFIRM", payload)
                self._show_confirm_banner(payload)
            elif kind == "timer_alert":
                self._append_chat("TIMER", payload)
            elif kind == "voice_empty":
                self._append_chat("OSCAR", payload)
                self._busy = False
                self._set_state(HudState.STANDBY, "SYSTEM ONLINE // STANDBY")
            elif kind == "error":
                self._append_chat("SYSTEM", payload)
                self._busy = False
                self._set_state(HudState.ERROR, "VOICE MODULE ALERT")
            elif kind == "turn_complete":
                self._handle_turn_complete(payload)

        self._root.after(40, self._poll_ui_queue)

    def _handle_turn_complete(self, payload: dict[str, Any]) -> None:
        result: AgentTurnResult = payload["result"]
        stt_s = payload["stt_seconds"]
        tts_s = payload["tts_seconds"]
        e2e_s = payload["e2e_seconds"]

        self._hide_confirm_banner()
        self._append_chat("OSCAR", result.reply)
        self._refresh_home_cards()
        self._refresh_audit_panel()

        stt_str = f"{stt_s:.3f}s" if stt_s is not None else "--"
        self._latency_var.set(
            f"STT: {stt_str}  |  LLM: {result.llm_seconds:.3f}s  |  "
            f"TOOL: {result.tool_seconds:.3f}s  |  TTS: {tts_s:.3f}s  |  E2E: {e2e_s:.3f}s"
        )

        self._busy = False
        self._set_state(HudState.STANDBY, "SYSTEM ONLINE // STANDBY")
        if result.should_exit:
            self._root.after(600, self._on_close)

    def _set_state(self, state: HudState, status_text: str) -> None:
        self._state = state
        self._status_var.set(status_text)

    def _show_confirm_banner(self, prompt: str) -> None:
        self._confirm_prompt_var.set(prompt)
        self._confirm_banner.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 8))

    def _hide_confirm_banner(self) -> None:
        self._confirm_banner.grid_forget()

    def _append_chat(self, speaker: str, message: str) -> None:
        self._chat_box.configure(state=tk.NORMAL)
        self._chat_box.insert(tk.END, f"[{speaker}] ", speaker)
        self._chat_box.insert(tk.END, f"{message}\n")
        self._chat_box.see(tk.END)
        self._chat_box.configure(state=tk.DISABLED)

    def _refresh_home_cards(self) -> None:
        home = self._agent._registry.get("mock_home_control")  # noqa: SLF001
        if not isinstance(home, MockHomeTool):
            return
        state = home.get_state()
        for name, badge in (("light", self._light_badge), ("fan", self._fan_badge)):
            val = state.get(name, "off").upper()
            badge.configure(
                text=val,
                fg=ACCENT_GREEN if val == "ON" else TEXT_MUTED,
            )
        active = [f"{k}={v}" for k, v in state.items()]
        self._mqtt_label.configure(text=f"SIMULATED STATE: {', '.join(active)}")

    def _refresh_audit_panel(self) -> None:
        path = Path(self._settings.safety.audit_log_path)
        if not path.exists():
            return
        lines = path.read_text(encoding="utf-8").splitlines()[-12:]
        self._audit_box.configure(state=tk.NORMAL)
        self._audit_box.delete("1.0", tk.END)
        for raw in reversed(lines):
            try:
                entry = json.loads(raw)
            except json.JSONDecodeError:
                continue
            tool = entry.get("chosen_tool", "?")
            risk = entry.get("risk_level", "?")
            ans = entry.get("confirmation_answer", "?")
            ok = bool(entry.get("result", {}).get("success", False))
            tag = "ALLOW" if ok else "BLOCK"
            status = "OK" if ok else "BLOCKED"
            self._audit_box.insert(tk.END, f"[{status}] {tool} ({risk})\n", tag)
            self._audit_box.insert(tk.END, f"  confirm={ans} | llm={entry.get('llm_provider')}\n", "META")
        self._audit_box.configure(state=tk.DISABLED)

    # ---- Arc-reactor canvas animation ----

    def _animate_hud(self) -> None:
        if self._closed:
            return
        canvas = self._canvas
        w = max(canvas.winfo_width(), 200)
        h = max(canvas.winfo_height(), 200)
        cx, cy = w / 2, h / 2
        radius = min(w, h) * 0.37
        color = STATE_COLORS.get(self._state, ACCENT_CYAN)

        speed = {
            HudState.STANDBY: 1.4,
            HudState.LISTENING: 3.5,
            HudState.THINKING: 5.5,
            HudState.CONFIRMING: 2.5,
            HudState.SPEAKING: 4.0,
            HudState.ERROR: 1.0,
        }[self._state]

        self._angle = (self._angle + speed) % 360.0
        self._pulse_phase = (self._pulse_phase + 0.14) % (2 * math.pi)
        pulse = 0.5 + 0.5 * math.sin(self._pulse_phase)

        canvas.delete("all")

        # Outer segmented rotating ring
        r_outer = radius * 1.05
        for offset in (0, 120, 240):
            canvas.create_arc(
                cx - r_outer,
                cy - r_outer,
                cx + r_outer,
                cy + r_outer,
                start=self._angle + offset,
                extent=82,
                style=tk.ARC,
                outline=color,
                width=3,
            )

        # Counter-rotating inner ring
        r_mid = radius * 0.80
        for offset in (0, 90, 180, 270):
            canvas.create_arc(
                cx - r_mid,
                cy - r_mid,
                cx + r_mid,
                cy + r_mid,
                start=(-self._angle * 1.4) + offset,
                extent=52,
                style=tk.ARC,
                outline=BORDER_CYAN if self._state == HudState.STANDBY else color,
                width=2,
            )

        # Pulsing core circle
        r_core = radius * (0.46 + 0.08 * pulse)
        canvas.create_oval(
            cx - r_core,
            cy - r_core,
            cx + r_core,
            cy + r_core,
            outline=color,
            width=2,
            fill="#0A1E30",
        )

        # Center equalizer bars when listening/speaking/thinking
        bar_count = 7
        bar_spacing = 7
        start_x = cx - ((bar_count - 1) * bar_spacing) / 2
        amp_scale = 18 if self._state in {HudState.LISTENING, HudState.SPEAKING, HudState.THINKING} else 5
        for idx in range(bar_count):
            bx = start_x + idx * bar_spacing
            bar_h = 4 + amp_scale * abs(math.sin(self._pulse_phase * 2.0 + idx * 0.7))
            canvas.create_line(bx, cy - bar_h / 2, bx, cy + bar_h / 2, fill=color, width=3)

        canvas.create_text(
            cx,
            cy + r_outer + 18,
            text=self._state.value,
            fill=color,
            font=("Consolas", 9, "bold"),
        )

        self._root.after(45, self._animate_hud)

    def _on_close(self) -> None:
        self._closed = True
        self._confirm_bridge.submit_answer("no")
        self._root.destroy()
