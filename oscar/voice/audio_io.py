"""Microphone capture with silence-based VAD and speaker WAV/PCM playback."""

from __future__ import annotations

import io
import logging
import threading
import time
import wave
from dataclasses import dataclass
from typing import Callable

import numpy as np

from oscar.core.errors import AudioIOError

logger = logging.getLogger(__name__)


@dataclass
class AudioCaptureResult:
    """Captured audio buffer along with speech detection status and timing."""

    audio: np.ndarray
    sample_rate: int
    has_speech: bool
    speech_end_time: float


def compute_rms(frame: np.ndarray) -> float:
    """Compute root-mean-square amplitude of a float32 audio frame."""
    if frame.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(frame.astype(np.float32)))))


def record_with_silence_detection(
    frames_iter,
    sample_rate: int = 16000,
    silence_timeout_seconds: float = 1.5,
    initial_wait_seconds: float | None = 5.0,
    max_record_seconds: float = 15.0,
    energy_threshold: float = 0.015,
    frame_duration_seconds: float = 0.08,
    on_level: Callable[[float], None] | None = None,
    on_speech_chunk: Callable[[np.ndarray], None] | None = None,
    partial_interval_seconds: float = 0.72,
    stop_event: threading.Event | None = None,
) -> AudioCaptureResult:
    """Pure-NumPy VAD state machine over an iterator of audio frames.

    Supports:
    - Optional infinite wait (``initial_wait_seconds=None``) for hands-free mode.
    - Real-time RMS level callbacks (``on_level``) for HUD waveform rendering.
    - Periodic audio snapshots (``on_speech_chunk``) so partial STT words can be
      displayed on screen while the user is still speaking.
    """
    collected: list[np.ndarray] = []
    pre_roll: list[np.ndarray] = []
    speech_started = False
    silence_elapsed = 0.0
    speech_elapsed = 0.0
    wait_elapsed = 0.0
    since_partial = 0.0
    speech_end_time = time.perf_counter()

    for frame in frames_iter:
        if stop_event is not None and stop_event.is_set():
            break

        arr = np.asarray(frame, dtype=np.float32).reshape(-1)
        rms = compute_rms(arr)
        if on_level is not None:
            on_level(min(1.0, rms / max(energy_threshold * 4.0, 1e-5)))

        if not speech_started:
            # Keep a tiny 2-frame pre-roll so the first syllable is never clipped.
            pre_roll.append(arr)
            if len(pre_roll) > 3:
                pre_roll.pop(0)

            if rms >= energy_threshold:
                speech_started = True
                collected.extend(pre_roll)
                pre_roll.clear()
                silence_elapsed = 0.0
                speech_elapsed = len(collected) * frame_duration_seconds
                since_partial = 0.0
                speech_end_time = time.perf_counter()
            else:
                wait_elapsed += frame_duration_seconds
                if initial_wait_seconds is not None and wait_elapsed >= initial_wait_seconds:
                    break
            continue

        collected.append(arr)
        speech_elapsed += frame_duration_seconds
        since_partial += frame_duration_seconds

        if rms >= energy_threshold:
            silence_elapsed = 0.0
            speech_end_time = time.perf_counter()
        else:
            silence_elapsed += frame_duration_seconds
            if silence_elapsed >= silence_timeout_seconds:
                break

        if (
            on_speech_chunk is not None
            and since_partial >= partial_interval_seconds
        ):
            since_partial = 0.0
            on_speech_chunk(np.concatenate(collected).astype(np.float32))

        if speech_elapsed >= max_record_seconds:
            break

    if not speech_started or not collected:
        return AudioCaptureResult(
            audio=np.zeros(0, dtype=np.float32),
            sample_rate=sample_rate,
            has_speech=False,
            speech_end_time=time.perf_counter(),
        )

    audio = np.concatenate(collected).astype(np.float32)
    return AudioCaptureResult(
        audio=audio,
        sample_rate=sample_rate,
        has_speech=True,
        speech_end_time=speech_end_time,
    )


class AudioIO:
    """Cross-platform microphone capture and speaker playback via ``sounddevice``."""

    def __init__(
        self,
        sample_rate: int = 16000,
        silence_timeout_seconds: float = 1.5,
        energy_threshold: float = 0.015,
    ) -> None:
        self._sample_rate = sample_rate
        self._silence_timeout_seconds = silence_timeout_seconds
        self._energy_threshold = energy_threshold

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def _import_sounddevice(self):
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise AudioIOError(
                "sounddevice is not installed. Run pip install -r requirements.txt."
            ) from exc
        return sd

    def record_until_silence(
        self,
        initial_wait_seconds: float | None = 5.0,
        max_record_seconds: float = 15.0,
        on_level: Callable[[float], None] | None = None,
        on_speech_chunk: Callable[[np.ndarray], None] | None = None,
        stop_event: threading.Event | None = None,
    ) -> AudioCaptureResult:
        """Record mono 16 kHz audio until ``silence_timeout_seconds`` after speech."""
        sd = self._import_sounddevice()
        frame_duration = 0.08
        blocksize = int(self._sample_rate * frame_duration)

        try:
            with sd.InputStream(
                samplerate=self._sample_rate,
                channels=1,
                dtype="float32",
                blocksize=blocksize,
            ) as stream:
                def _frames():
                    while stop_event is None or not stop_event.is_set():
                        data, _overflowed = stream.read(blocksize)
                        yield data[:, 0]

                return record_with_silence_detection(
                    _frames(),
                    sample_rate=self._sample_rate,
                    silence_timeout_seconds=self._silence_timeout_seconds,
                    initial_wait_seconds=initial_wait_seconds,
                    max_record_seconds=max_record_seconds,
                    energy_threshold=self._energy_threshold,
                    frame_duration_seconds=frame_duration,
                    on_level=on_level,
                    on_speech_chunk=on_speech_chunk,
                    stop_event=stop_event,
                )
        except AudioIOError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise AudioIOError(
                "Microphone could not be opened. Check audio permissions or use --text mode."
            ) from exc

    def play_pcm(self, audio: np.ndarray, sample_rate: int) -> None:
        """Play a NumPy audio array synchronously through the default speaker."""
        sd = self._import_sounddevice()
        try:
            sd.play(audio, samplerate=sample_rate)
            sd.wait()
        except Exception as exc:  # noqa: BLE001
            raise AudioIOError(f"Speaker playback failed: {exc}") from exc

    def play_wav_bytes(self, wav_bytes: bytes) -> None:
        """Decode WAV bytes in memory and play them through the speaker."""
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            rate = wf.getframerate()
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())

        if sample_width != 2:
            raise AudioIOError(f"Unsupported WAV sample width: {sample_width} bytes.")

        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if channels > 1:
            samples = samples.reshape(-1, channels)
        self.play_pcm(samples, rate)
