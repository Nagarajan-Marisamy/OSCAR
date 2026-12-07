"""Text-to-speech interfaces, multilingual offline Piper voices, and pyttsx3 fallback."""

from __future__ import annotations

import io
import logging
import shutil
import subprocess
import threading
import wave
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from oscar.config.settings import VoiceSettings
from oscar.core.errors import VoiceError
from oscar.voice.audio_io import AudioIO

logger = logging.getLogger(__name__)


def detect_script_language(text: str) -> str:
    """Detect whether text uses Tamil, Malayalam, Hindi (Devanagari), or English script."""
    for ch in text:
        code = ord(ch)
        if 0x0B80 <= code <= 0x0BFF:
            return "ta"
        if 0x0D00 <= code <= 0x0D7F:
            return "ml"
        if 0x0900 <= code <= 0x097F:
            return "hi"
    return "en"


class TextToSpeech(ABC):
    """Abstract interface for spoken voice synthesis."""

    @property
    @abstractmethod
    def engine_name(self) -> str:
        """Identifier of the active TTS backend."""

    @abstractmethod
    def speak(self, text: str) -> None:
        """Synthesize and play ``text`` aloud."""


class PiperTTS(TextToSpeech):
    """Local offline TTS via Piper (Python ``piper-tts`` package or ``piper`` CLI)."""

    def __init__(
        self,
        model_path: Path | str,
        audio_io: AudioIO | None = None,
    ) -> None:
        self._model_path = Path(model_path)
        if not model_path or not self._model_path.exists():
            raise VoiceError(f"Piper voice model not found: {model_path!r}")

        self._audio_io = audio_io or AudioIO()
        self._piper_voice: Any | None = None
        self._syn_config: Any | None = None
        self._piper_cli = shutil.which("piper")

        try:
            from piper_tts.config import SynthesisConfig
            from piper_tts.voice import PiperVoice

            self._piper_voice = PiperVoice.load(str(self._model_path))
            # Slightly measured pacing (1.05x) keeps articulation crisp and easy to follow.
            self._syn_config = SynthesisConfig(length_scale=1.05)
        except ImportError:
            try:
                from piper.voice import PiperVoice

                self._piper_voice = PiperVoice.load(str(self._model_path))
            except ImportError:
                self._piper_voice = None
            except Exception as exc:  # noqa: BLE001
                raise VoiceError(f"Failed to load Piper voice model: {exc}") from exc
        except Exception as exc:  # noqa: BLE001
            raise VoiceError(f"Failed to load Piper voice model: {exc}") from exc

        if self._piper_voice is None and self._piper_cli is None:
            raise VoiceError(
                "Neither piper-tts Python package nor piper CLI executable is installed."
            )

    @property
    def engine_name(self) -> str:
        return "piper"

    def speak(self, text: str) -> None:
        cleaned = text.strip()
        if not cleaned:
            return

        wav_bytes = self._synthesize_wav(cleaned)
        self._audio_io.play_wav_bytes(wav_bytes)

    def _synthesize_wav(self, text: str) -> bytes:
        if self._piper_voice is not None:
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                if hasattr(self._piper_voice, "synthesize_wav"):
                    self._piper_voice.synthesize_wav(text, wf, syn_config=self._syn_config)
                else:
                    self._piper_voice.synthesize(text, wf)
            return buf.getvalue()

        assert self._piper_cli is not None
        proc = subprocess.run(
            [self._piper_cli, "--model", str(self._model_path), "--output-raw"],
            input=text.encode("utf-8"),
            capture_output=True,
            check=False,
            timeout=15,
        )
        if proc.returncode != 0 or not proc.stdout:
            stderr = proc.stderr.decode("utf-8", errors="ignore").strip()
            raise VoiceError(f"Piper CLI synthesis failed: {stderr or proc.returncode}")

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(22050)
            wf.writeframes(proc.stdout)
        return buf.getvalue()


class MultiLingualPiperTTS(TextToSpeech):
    """Routes English, Hindi, and Malayalam replies to their matching male Piper voice."""

    def __init__(self, voices_by_lang: dict[str, TextToSpeech]) -> None:
        if "en" not in voices_by_lang:
            raise VoiceError("MultiLingualPiperTTS requires at least an 'en' voice.")
        self._voices = voices_by_lang

    @property
    def engine_name(self) -> str:
        return "piper"

    def speak(self, text: str) -> None:
        lang = detect_script_language(text)
        engine = self._voices.get(lang) or self._voices["en"]
        engine.speak(text)


class Pyttsx3TTS(TextToSpeech):
    """Cross-platform offline fallback TTS using ``pyttsx3``."""

    def __init__(self, engine: Any | None = None) -> None:
        self._lock = threading.Lock()
        self._engine = engine
        if self._engine is None:
            try:
                import pyttsx3

                self._engine = pyttsx3.init()
                self._configure_clear_male_voice(self._engine)
            except Exception as exc:  # noqa: BLE001
                raise VoiceError(f"pyttsx3 failed to initialize: {exc}") from exc

    @staticmethod
    def _configure_clear_male_voice(engine: Any) -> None:
        """Prefer a neutral male English voice and clear speaking rate if available."""
        try:
            engine.setProperty("rate", 168)
            voices = engine.getProperty("voices") or []
            preferred_tokens = ("david", "mark", "guy", "daniel", "george", "male")
            for voice in voices:
                name = str(getattr(voice, "name", "")).lower()
                gender = str(getattr(voice, "gender", "")).lower()
                if any(tok in name for tok in preferred_tokens) or gender == "male":
                    engine.setProperty("voice", voice.id)
                    break
        except Exception:  # noqa: BLE001
            pass

    @property
    def engine_name(self) -> str:
        return "pyttsx3"

    def speak(self, text: str) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        with self._lock:
            try:
                self._engine.say(cleaned)
                self._engine.runAndWait()
            except Exception as exc:  # noqa: BLE001
                raise VoiceError(f"pyttsx3 playback failed: {exc}") from exc


class FallbackTTS(TextToSpeech):
    """Tries primary TTS (Piper) and automatically falls back to secondary (pyttsx3)."""

    def __init__(self, primary: TextToSpeech | None, fallback: TextToSpeech) -> None:
        self._primary = primary
        self._fallback = fallback
        self._use_fallback = primary is None

    @property
    def engine_name(self) -> str:
        if self._use_fallback or self._primary is None:
            return self._fallback.engine_name
        return self._primary.engine_name

    def speak(self, text: str) -> None:
        if not self._use_fallback and self._primary is not None:
            try:
                self._primary.speak(text)
                return
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Primary TTS '%s' failed (%s); switching to '%s'.",
                    self._primary.engine_name,
                    exc,
                    self._fallback.engine_name,
                )
                self._use_fallback = True

        self._fallback.speak(text)


def create_tts_engine(
    voice_settings: VoiceSettings,
    audio_io: AudioIO | None = None,
) -> TextToSpeech:
    """Build multilingual Piper TTS (EN/HI/ML) with automatic fallback to pyttsx3."""
    if voice_settings.tts_engine == "pyttsx3":
        return Pyttsx3TTS()

    primary: TextToSpeech | None = None
    try:
        voices: dict[str, TextToSpeech] = {
            "en": PiperTTS(model_path=voice_settings.piper_model_path, audio_io=audio_io)
        }
        for code, path_str in (
            ("hi", voice_settings.piper_hi_model_path),
            ("ml", voice_settings.piper_ml_model_path),
            ("ta", voice_settings.piper_ta_model_path),
        ):
            if path_str and Path(path_str).exists():
                try:
                    voices[code] = PiperTTS(model_path=path_str, audio_io=audio_io)
                except VoiceError as exc:
                    logger.warning("Optional %s Piper voice skipped: %s", code, exc)
        primary = MultiLingualPiperTTS(voices)
    except VoiceError as exc:
        logger.warning("Piper TTS unavailable (%s); falling back to pyttsx3.", exc)

    fallback = Pyttsx3TTS()
    return FallbackTTS(primary=primary, fallback=fallback)
