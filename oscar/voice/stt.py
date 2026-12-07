"""Speech-to-text interface and CPU-friendly ``faster-whisper`` implementation."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from oscar.config.settings import VoiceSettings
from oscar.core.errors import VoiceError

logger = logging.getLogger(__name__)


class SpeechToText(ABC):
    """Abstract interface for speech transcription engines."""

    @abstractmethod
    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        """Transcribe mono audio samples into plain text."""


_OSCAR_INITIAL_PROMPT = (
    "Hey Oscar, turn on the light, turn off the light, turn on the fan, "
    "turn off the fan, what time is it, set a timer, search for, yes, no, stop, cancel, goodbye."
)


class FasterWhisperSTT(SpeechToText):
    """Offline CPU speech-to-text powered by ``faster-whisper`` (int8 quantized)."""

    def __init__(
        self,
        model_size: str = "base",
        compute_type: str = "int8",
        language: str = "en",
        model: Any | None = None,
    ) -> None:
        self._model_size = model_size
        self._compute_type = compute_type
        self._language = language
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

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        if audio.size == 0:
            return ""

        # faster-whisper expects 16 kHz mono float32 samples in [-1.0, 1.0].
        samples = np.asarray(audio).reshape(-1)
        if samples.dtype == np.int16:
            samples = samples.astype(np.float32) / 32768.0
        else:
            samples = samples.astype(np.float32)

        if sample_rate != 16000 and sample_rate > 0:
            # Simple linear resampling if a device records at a non-16k rate.
            target_len = int(len(samples) * 16000 / sample_rate)
            if target_len > 0:
                x_old = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
                x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
                samples = np.interp(x_new, x_old, samples).astype(np.float32)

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
            if not self._model_size.endswith(".en"):
                transcribe_kwargs["language"] = self._language

            segments, _info = self._model.transcribe(samples, **transcribe_kwargs)
            text = " ".join(seg.text.strip() for seg in segments if getattr(seg, "text", "").strip())
            return text.strip()
        except Exception as exc:  # noqa: BLE001
            raise VoiceError(f"Speech transcription failed: {exc}") from exc


def create_stt_engine(voice_settings: VoiceSettings) -> SpeechToText:
    """Create the configured ``FasterWhisperSTT`` engine."""
    return FasterWhisperSTT(
        model_size=voice_settings.stt_model_size,
        compute_type=voice_settings.stt_compute_type,
        language=voice_settings.language,
    )
