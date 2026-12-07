"""Wake-word detection interface with openWakeWord and push-to-talk fallback."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable

from oscar.config.settings import VoiceSettings
from oscar.core.errors import VoiceError

logger = logging.getLogger(__name__)


class WakeWordDetector(ABC):
    """Abstract interface for wake-word or push-to-talk activation."""

    @property
    @abstractmethod
    def mode_name(self) -> str:
        """Short label describing the active detector (e.g., 'openwakeword', 'push_to_talk')."""

    @abstractmethod
    def wait_for_wake_word(self) -> float:
        """Block until activation is detected and return detection latency in seconds."""

    def close(self) -> None:
        """Release any microphone or model resources."""


class PushToTalkDetector(WakeWordDetector):
    """Fallback activation: user presses Enter to start speaking."""

    def __init__(
        self,
        prompt: str = "Press Enter to talk (or Ctrl+C to quit)...",
        input_fn: Callable[[str], str] = input,
    ) -> None:
        self._prompt = prompt
        self._input_fn = input_fn

    @property
    def mode_name(self) -> str:
        return "push_to_talk"

    def wait_for_wake_word(self) -> float:
        t0 = time.perf_counter()
        self._input_fn(self._prompt)
        return time.perf_counter() - t0


class OpenWakeWordDetector(WakeWordDetector):
    """Local CPU wake-word detector backed by ``openwakeword``."""

    def __init__(
        self,
        model_path: Path | str,
        threshold: float = 0.5,
        sample_rate: int = 16000,
    ) -> None:
        path = Path(model_path)
        if not path.exists():
            raise VoiceError(f"Custom wake-word model not found: {path}")

        try:
            from openwakeword.model import Model as OWWModel
            import sounddevice as sd
        except ImportError as exc:
            raise VoiceError(
                "openwakeword or sounddevice is not installed for wake-word detection."
            ) from exc

        self._sd = sd
        self._sample_rate = sample_rate
        self._threshold = threshold
        self._model = OWWModel(wakeword_models=[str(path)])

    @property
    def mode_name(self) -> str:
        return "openwakeword"

    def wait_for_wake_word(self) -> float:
        import numpy as np

        chunk_samples = 1280  # 80 ms at 16 kHz, standard openWakeWord frame size
        t0 = time.perf_counter()
        logger.info("Listening for wake word...")

        with self._sd.InputStream(
            samplerate=self._sample_rate,
            channels=1,
            dtype="int16",
            blocksize=chunk_samples,
        ) as stream:
            while True:
                frames, _overflowed = stream.read(chunk_samples)
                pcm = np.asarray(frames[:, 0], dtype=np.int16)
                scores = self._model.predict(pcm)
                if any(score >= self._threshold for score in scores.values()):
                    self._model.reset()
                    return time.perf_counter() - t0


def create_wake_word_detector(voice_settings: VoiceSettings) -> WakeWordDetector:
    """Create openWakeWord detector if a custom model is available, else push-to-talk."""
    if voice_settings.use_push_to_talk:
        logger.info("Wake word disabled by config; using push-to-talk.")
        return PushToTalkDetector()

    model_path = voice_settings.wake_word_model_path.strip()
    if not model_path or not Path(model_path).exists():
        logger.info(
            "No custom '%s' wake-word model found; falling back to push-to-talk.",
            voice_settings.wake_word,
        )
        return PushToTalkDetector()

    try:
        return OpenWakeWordDetector(
            model_path=model_path,
            sample_rate=voice_settings.sample_rate,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "openWakeWord failed to initialize (%s); falling back to push-to-talk.",
            exc,
        )
        return PushToTalkDetector()
