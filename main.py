"""Entry point for OSCAR (Open-source Speech-driven Command and Automation Responder)."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Callable

from oscar.config.settings import OscarSettings, configure_logging, load_settings
from oscar.core.agent import AgentTurnResult, OscarAgent
from oscar.core.errors import ConfigError
from oscar.core.state import ConversationState
from oscar.llm.auto import AutoLLMProvider
from oscar.llm.base import LLMProvider
from oscar.llm.gemini import GeminiLLMProvider
from oscar.llm.mock import MockLLMProvider
from oscar.safety.audit import AuditLogger
from oscar.safety.confirmation import ConfirmationHandler
from oscar.safety.permissions import PermissionManager
from oscar.tools.registry import ToolRegistry
from oscar.tools.timer_tool import TimerTool

logger = logging.getLogger(__name__)


def build_llm_provider(settings: OscarSettings, force_mock: bool = False) -> LLMProvider:
    """Construct the LLM provider with optional automatic online/offline fallback."""
    if force_mock or settings.llm.provider == "mock":
        return MockLLMProvider()

    api_key = settings.get_gemini_api_key()
    if settings.llm.auto_offline_fallback:
        primary: LLMProvider | None = None
        if api_key:
            primary = GeminiLLMProvider(
                api_key=api_key,
                model=settings.llm.gemini_model,
                temperature=settings.llm.temperature,
                max_output_tokens=settings.llm.max_output_tokens,
                request_timeout_seconds=settings.llm.request_timeout_seconds,
            )
        else:
            logger.info("GEMINI_API_KEY not set; starting in automatic offline mode.")
        return AutoLLMProvider(primary=primary, fallback=MockLLMProvider())

    return GeminiLLMProvider(
        api_key=api_key,
        model=settings.llm.gemini_model,
        temperature=settings.llm.temperature,
        max_output_tokens=settings.llm.max_output_tokens,
        request_timeout_seconds=settings.llm.request_timeout_seconds,
    )


def build_agent(
    settings: OscarSettings,
    prompt_fn: Callable[[str], None],
    listen_fn: Callable[[float], str | None],
    on_timer_complete: Callable[[str], None],
    force_mock_llm: bool = False,
) -> OscarAgent:
    """Wire together tools, safety policies, LLM, and agent loop."""
    llm = build_llm_provider(settings, force_mock=force_mock_llm)

    registry = ToolRegistry()
    registry.discover()

    timer_tool = registry.get("set_timer")
    if isinstance(timer_tool, TimerTool):
        timer_tool.set_on_complete(on_timer_complete)

    permissions = PermissionManager(
        allow_high_risk=settings.safety.allow_high_risk,
        trusted_medium_tools=settings.safety.trusted_medium_tools,
    )
    confirmation = ConfirmationHandler(
        prompt_fn=prompt_fn,
        listen_fn=listen_fn,
        timeout_seconds=settings.safety.confirmation_timeout_seconds,
    )
    audit = AuditLogger(
        log_path=settings.safety.audit_log_path,
        secrets_to_redact=[settings.get_gemini_api_key()],
    )
    state = ConversationState(max_history_turns=settings.agent.max_history_turns)

    return OscarAgent(
        llm=llm,
        registry=registry,
        permissions=permissions,
        confirmation=confirmation,
        audit=audit,
        state=state,
        max_tool_calls_per_request=settings.agent.max_tool_calls_per_request,
    )


def run_text_mode(
    settings: OscarSettings,
    force_mock_llm: bool = False,
    show_latency: bool = False,
    speak_replies: bool = False,
) -> int:
    """Run OSCAR in interactive keyboard mode for development without a microphone."""
    tts = None
    if speak_replies:
        try:
            from oscar.voice.tts import create_tts_engine

            tts = create_tts_engine(settings.voice)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Spoken output unavailable in text mode: %s", exc)

    def output_reply(text: str) -> None:
        print(f"OSCAR: {text}")
        if tts is not None:
            try:
                tts.speak(text)
            except Exception as exc:  # noqa: BLE001
                logger.warning("TTS playback failed in text mode: %s", exc)

    def read_confirmation(_timeout: float) -> str | None:
        try:
            return input("Confirm > ")
        except EOFError:
            return None

    agent = build_agent(
        settings=settings,
        prompt_fn=output_reply,
        listen_fn=read_confirmation,
        on_timer_complete=lambda msg: output_reply(f"[Timer] {msg}"),
        force_mock_llm=force_mock_llm,
    )

    mode_label = "mock LLM" if (force_mock_llm or settings.llm.provider == "mock") else settings.llm.gemini_model
    print(f"OSCAR text mode ready ({mode_label}). Type 'goodbye' or 'exit' to quit.")

    while True:
        try:
            user_input = input("You > ")
        except (EOFError, KeyboardInterrupt):
            print("\nOSCAR: Goodbye.")
            break

        t_start = time.perf_counter()
        result: AgentTurnResult = agent.handle_input(user_input)

        t_tts_start = time.perf_counter()
        output_reply(result.reply)
        tts_seconds = time.perf_counter() - t_tts_start
        e2e_seconds = t_tts_start - t_start

        if show_latency:
            print(
                f"[latency] llm={result.llm_seconds:.3f}s "
                f"tool={result.tool_seconds:.3f}s "
                f"tts={tts_seconds:.3f}s "
                f"e2e={e2e_seconds:.3f}s"
            )
        logger.info(
            "Turn latency (text): llm=%.3fs tool=%.3fs tts=%.3fs e2e=%.3fs",
            result.llm_seconds,
            result.tool_seconds,
            tts_seconds,
            e2e_seconds,
        )

        if result.should_exit:
            break

    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line flags for OSCAR."""
    parser = argparse.ArgumentParser(
        prog="oscar",
        description="OSCAR: Open-source Speech-driven Command and Automation Responder",
    )
    parser.add_argument(
        "--text",
        action="store_true",
        help="Run in keyboard text mode (no microphone required).",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch the Jarvis-inspired HUD desktop GUI (supports text and push-to-talk voice).",
    )
    parser.add_argument(
        "--mock-llm",
        action="store_true",
        help="Force the offline scripted mock LLM provider (no API key or internet).",
    )
    parser.add_argument(
        "--show-latency",
        action="store_true",
        help="Print per-stage latency summary after each turn in --text mode.",
    )
    parser.add_argument(
        "--speak",
        action="store_true",
        help="Also speak replies aloud via TTS while running in --text mode.",
    )
    parser.add_argument(
        "--no-speak",
        action="store_true",
        help="Mute spoken TTS replies at startup in --gui mode.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to a custom config.yaml file.",
    )
    return parser.parse_args(argv)


def run_voice_mode(
    settings: OscarSettings,
    force_mock_llm: bool = False,
    show_latency: bool = False,
) -> int:
    """Run OSCAR in full voice mode: wake word/PTT -> STT -> agent -> TTS."""
    from oscar.core.errors import VoiceError
    from oscar.voice.audio_io import AudioIO
    from oscar.voice.stt import create_stt_engine
    from oscar.voice.tts import create_tts_engine
    from oscar.voice.wake_word import create_wake_word_detector

    audio_io = AudioIO(
        sample_rate=settings.voice.sample_rate,
        silence_timeout_seconds=settings.voice.silence_timeout_seconds,
    )
    wake_detector = create_wake_word_detector(settings.voice)
    stt = create_stt_engine(
        settings.voice,
        api_key="" if force_mock_llm else settings.get_gemini_api_key(),
        gemini_model=settings.llm.gemini_model,
    )
    tts = create_tts_engine(settings.voice, audio_io=audio_io)

    def speak_safely(text: str) -> None:
        logger.info("OSCAR says: %s", text)
        try:
            tts.speak(text)
        except VoiceError as exc:
            logger.error("TTS playback error: %s", exc)

    def listen_for_confirmation(timeout_seconds: float) -> str | None:
        capture = audio_io.record_until_silence(
            initial_wait_seconds=timeout_seconds,
            max_record_seconds=max(5.0, timeout_seconds),
        )
        if not capture.has_speech:
            raise TimeoutError("No spoken confirmation heard before timeout.")
        return stt.transcribe(capture.audio, capture.sample_rate)

    agent = build_agent(
        settings=settings,
        prompt_fn=speak_safely,
        listen_fn=listen_for_confirmation,
        on_timer_complete=speak_safely,
        force_mock_llm=force_mock_llm,
    )

    logger.info(
        "OSCAR voice mode ready (wake=%s, stt=%s, tts=%s).",
        wake_detector.mode_name,
        settings.voice.stt_model_size,
        tts.engine_name,
    )
    speak_safely("OSCAR is ready.")

    try:
        while True:
            try:
                wake_seconds = wake_detector.wait_for_wake_word()
                capture = audio_io.record_until_silence()

                if not capture.has_speech:
                    speak_safely("I didn't catch that, please say it again.")
                    continue

                t_stt = time.perf_counter()
                transcript = stt.transcribe(capture.audio, capture.sample_rate)
                stt_seconds = time.perf_counter() - t_stt

                if not transcript:
                    speak_safely("I didn't catch that, please say it again.")
                    continue

                logger.info("User transcript: %s", transcript)
                result: AgentTurnResult = agent.handle_input(transcript)

                # End-to-end latency is measured from end of user speech to start of reply.
                e2e_seconds = time.perf_counter() - capture.speech_end_time
                t_tts = time.perf_counter()
                speak_safely(result.reply)
                tts_seconds = time.perf_counter() - t_tts

                latency_msg = (
                    f"wake={wake_seconds:.3f}s stt={stt_seconds:.3f}s "
                    f"llm={result.llm_seconds:.3f}s tool={result.tool_seconds:.3f}s "
                    f"tts={tts_seconds:.3f}s e2e={e2e_seconds:.3f}s"
                )
                logger.info("Turn latency (voice): %s", latency_msg)
                if show_latency:
                    print(f"[latency] {latency_msg}")

                if result.should_exit:
                    break
            except VoiceError as exc:
                logger.error("Voice pipeline error: %s", exc)
                speak_safely("Sorry, there was an audio error. Please try again.")
    except (KeyboardInterrupt, EOFError):
        logger.info("Voice loop interrupted by user.")
        speak_safely("Goodbye.")
    finally:
        wake_detector.close()

    return 0


def run_gui_mode(
    settings: OscarSettings,
    force_mock_llm: bool = False,
    speak_replies: bool = True,
) -> int:
    """Launch the Jarvis-style HUD desktop GUI."""
    from oscar.gui.jarvis_hud import JarvisHUD

    def make_agent(
        prompt_fn: Callable[[str], None],
        listen_fn: Callable[[float], str | None],
        on_timer: Callable[[str], None],
    ) -> OscarAgent:
        return build_agent(
            settings=settings,
            prompt_fn=prompt_fn,
            listen_fn=listen_fn,
            on_timer_complete=on_timer,
            force_mock_llm=force_mock_llm,
        )

    hud = JarvisHUD(
        settings=settings,
        agent_factory=make_agent,
        force_mock_llm=force_mock_llm,
        speak_replies=speak_replies,
    )
    return hud.run()


def main(argv: list[str] | None = None) -> int:
    """Load configuration, initialize logging, and start the requested mode."""
    args = parse_args(argv)
    try:
        settings = load_settings(config_path=args.config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    # Keep console logging quieter in interactive text/GUI mode so output stays clean.
    configure_logging(settings, console=not (args.text or args.gui))

    if args.gui:
        try:
            return run_gui_mode(
                settings=settings,
                force_mock_llm=args.mock_llm,
                speak_replies=not args.no_speak,
            )
        except ConfigError as exc:
            print(f"OSCAR startup error: {exc}", file=sys.stderr)
            return 1

    if args.text:
        try:
            return run_text_mode(
                settings=settings,
                force_mock_llm=args.mock_llm,
                show_latency=args.show_latency,
                speak_replies=args.speak,
            )
        except ConfigError as exc:
            print(f"OSCAR startup error: {exc}", file=sys.stderr)
            return 1

    try:
        return run_voice_mode(
            settings=settings,
            force_mock_llm=args.mock_llm,
            show_latency=args.show_latency,
        )
    except ConfigError as exc:
        print(f"OSCAR startup error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        logger.exception("Voice mode failed to start.")
        print(f"Voice mode startup error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
