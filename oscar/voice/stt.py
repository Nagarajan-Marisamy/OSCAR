"""Speech-to-text interfaces and multilingual Indian-accent implementations.

Supports:
- ``GeminiAudioSTT`` (online): transcribes Indian-accented English, Hindi, and
  Malayalam in ~1.5s directly from 16 kHz WAV audio via ``gemini-3.5-flash-lite``.
- ``FasterWhisperSTT`` (offline CPU): quantized ``int8`` local Whisper fallback
  supporting English, Hindi, Malayalam, or auto-detection.
- ``HybridSTT``: uses ``GeminiAudioSTT`` when online and falls back seamlessly
  to ``FasterWhisperSTT`` when offline.
"""

from __future__ import annotations

import io
import logging
import time
import wave
from abc import ABC, abstractmethod
from typing import Any, Callable

import numpy as np

from oscar.config.settings import VoiceSettings
from oscar.core.errors import VoiceError
from oscar.llm.auto import check_internet_available

logger = logging.getLogger(__name__)

_OSCAR_INITIAL_PROMPT = (
    "Hey Oscar, namaste, namaskaram, vanakkam, open Google Chrome, Word, Excel, "
    "what time is it, turn on the light, turn off the fan, set a timer, yes, no, stop, goodbye."
)

SUPPORTED_LANGUAGES = ("auto", "en", "hi", "ml", "ta")


def normalize_audio_for_stt(audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """Convert audio to 16 kHz mono float32 and gently boost quiet laptop microphones."""
    samples = np.asarray(audio).reshape(-1)
    if samples.size == 0:
        return samples.astype(np.float32)

    if samples.dtype == np.int16:
        samples = samples.astype(np.float32) / 32768.0
    else:
        samples = samples.astype(np.float32)

    # Remove DC offset and softly normalize quiet mic captures without clipping.
    samples = samples - float(np.mean(samples))
    peak = float(np.max(np.abs(samples)))
    if 0.005 < peak < 0.35:
        gain = min(6.0, 0.55 / peak)
        samples = np.clip(samples * gain, -1.0, 1.0)

    if sample_rate != 16000 and sample_rate > 0:
        target_len = int(len(samples) * 16000 / sample_rate)
        if target_len > 0:
            x_old = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
            samples = np.interp(x_new, x_old, samples).astype(np.float32)

    return samples


def pcm_to_wav_bytes(samples: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Encode float32 [-1.0, 1.0] mono samples into 16-bit PCM WAV bytes."""
    clipped = np.clip(samples, -1.0, 1.0)
    int16_pcm = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16_pcm.tobytes())
    return buf.getvalue()


class SpeechToText(ABC):
    """Abstract interface for speech transcription engines."""

    @property
    def language(self) -> str:
        """Current language setting ('auto', 'en', 'hi', or 'ml')."""
        return "auto"

    def set_language(self, language: str) -> None:
        """Update the active language mode if supported by this STT backend."""

    @abstractmethod
    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        """Transcribe mono audio samples into plain text."""

    def transcribe_partial(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        """Optional fast local partial transcription while the user is still speaking."""
        return self.transcribe(audio, sample_rate)


class FasterWhisperSTT(SpeechToText):
    """Offline CPU speech-to-text powered by ``faster-whisper`` (int8 quantized)."""

    def __init__(
        self,
        model_size: str = "base",
        compute_type: str = "int8",
        language: str = "auto",
        model: Any | None = None,
    ) -> None:
        self._model_size = model_size
        self._compute_type = compute_type
        self._language = language if language in SUPPORTED_LANGUAGES else "auto"
        self._model = model

        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise VoiceError(
                    "faster-whisper is not installed. Run pip install -r requirements.txt."
                ) from exc

            logger.info(
                "Loading faster-whisper model '%s' on CPU (compute_type=%s)...",
                self._model_size,
                self._compute_type,
            )
            self._model = WhisperModel(
                self._model_size,
                device="cpu",
                compute_type=self._compute_type,
                cpu_threads=4,
            )

    @property
    def language(self) -> str:
        return self._language

    def set_language(self, language: str) -> None:
        if language in SUPPORTED_LANGUAGES:
            self._language = language

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        if audio.size == 0:
            return ""

        samples = normalize_audio_for_stt(audio, sample_rate=sample_rate)
        try:
            transcribe_kwargs: dict[str, Any] = {
                "beam_size": 1,
                "best_of": 1,
                "without_timestamps": True,
                "condition_on_previous_text": False,
                "initial_prompt": _OSCAR_INITIAL_PROMPT,
                "vad_filter": True,
                "vad_parameters": {"min_silence_duration_ms": 300},
            }
            if self._model_size.endswith(".en"):
                pass
            elif self._language == "auto":
                transcribe_kwargs["language"] = None
            else:
                transcribe_kwargs["language"] = self._language

            segments, _info = self._model.transcribe(samples, **transcribe_kwargs)
            text = " ".join(seg.text.strip() for seg in segments if getattr(seg, "text", "").strip())
            return text.strip()
        except Exception as exc:  # noqa: BLE001
            raise VoiceError(f"Speech transcription failed: {exc}") from exc


class GeminiAudioSTT(SpeechToText):
    """High-accuracy online STT for Indian English, Hindi, and Malayalam via Gemini."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        language: str = "auto",
        client: Any | None = None,
    ) -> None:
        self._model = model
        self._language = language if language in SUPPORTED_LANGUAGES else "auto"
        self._client = client
        if self._client is None:
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=12000),
            )

    @property
    def language(self) -> str:
        return self._language

    def set_language(self, language: str) -> None:
        if language in SUPPORTED_LANGUAGES:
            self._language = language

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        if audio.size == 0:
            return ""
        from google.genai import types

        samples = normalize_audio_for_stt(audio, sample_rate=sample_rate)
        wav_bytes = pcm_to_wav_bytes(samples, sample_rate=16000)

        lang_hint = {
            "en": "The speaker is speaking Indian-accented English.",
            "hi": "The speaker is speaking Hindi (write in Devanagari script) or Hinglish.",
            "ml": "The speaker is speaking Malayalam (write in Malayalam script).",
            "ta": "The speaker is speaking Tamil (write in Tamil script).",
            "auto": (
                "The speaker has an Indian accent and is speaking English, Hindi, Malayalam, or Tamil "
                "(or mixed Hinglish/Manglish/Tanglish). ONLY output Latin (English), Devanagari (Hindi), "
                "Malayalam, or Tamil script — never Telugu, Kannada, or other scripts."
            ),
        }[self._language]

        prompt = (
            f"Transcribe the exact spoken words in this audio. {lang_hint} "
            "Output ONLY the transcribed text with no quotes or extra commentary. "
            "If there is only silence or noise, output an empty string."
        )

        # Note: Do not attach ThinkingConfig here; gemini-3.5-flash-lite audio expects default config.
        response = self._client.models.generate_content(
            model=self._model,
            contents=[
                types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
                prompt,
            ],
            config=types.GenerateContentConfig(temperature=0.0),
        )
        return (getattr(response, "text", None) or "").strip()


class HybridSTT(SpeechToText):
    """Uses online ``GeminiAudioSTT`` for accurate EN/HI/ML and falls back offline to Whisper."""

    def __init__(
        self,
        primary: SpeechToText | None,
        fallback: SpeechToText,
        connectivity_check: Callable[[], bool] = check_internet_available,
        cache_ttl_seconds: float = 15.0,
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._connectivity_check = connectivity_check
        self._cache_ttl_seconds = cache_ttl_seconds
        self._last_checked_at = 0.0
        self._is_online = False
        self._refresh_connectivity(force=True)

    @property
    def language(self) -> str:
        return self._fallback.language

    def set_language(self, language: str) -> None:
        self._fallback.set_language(language)
        if self._primary is not None:
            self._primary.set_language(language)

    def _refresh_connectivity(self, force: bool = False) -> bool:
        if self._primary is None:
            self._is_online = False
            return False
        now = time.monotonic()
        if not force and (now - self._last_checked_at) < self._cache_ttl_seconds:
            return self._is_online
        self._is_online = bool(self._connectivity_check())
        self._last_checked_at = now
        return self._is_online

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        if self._primary is not None and self._refresh_connectivity():
            try:
                return self._primary.transcribe(audio, sample_rate)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Online STT failed (%s); falling back to local Whisper.", exc)
                self._is_online = False
                self._last_checked_at = time.monotonic()

        return self._fallback.transcribe(audio, sample_rate)

    def transcribe_partial(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        # Keep live mid-speech captions purely local so we don't spam cloud API calls.
        return self._fallback.transcribe(audio, sample_rate)


def create_stt_engine(
    voice_settings: VoiceSettings,
    api_key: str = "",
    gemini_model: str = "gemini-3.5-flash-lite",
) -> SpeechToText:
    """Create local ``FasterWhisperSTT``, wrapped with ``GeminiAudioSTT`` when online."""
    local_stt = FasterWhisperSTT(
        model_size=voice_settings.stt_model_size,
        compute_type=voice_settings.stt_compute_type,
        language=voice_settings.language,
    )
    if voice_settings.use_cloud_stt_when_online and api_key.strip():
        try:
            cloud_stt = GeminiAudioSTT(
                api_key=api_key.strip(),
                model=gemini_model,
                language=voice_settings.language,
            )
            return HybridSTT(primary=cloud_stt, fallback=local_stt)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Cloud STT init failed (%s); using local Whisper only.", exc)

    return local_stt
