"""Offline unit tests for the voice layer using mocked audio, STT, TTS, and wake word."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from oscar.config.settings import VoiceSettings
from oscar.core.errors import VoiceError
from oscar.voice.audio_io import record_with_silence_detection
from oscar.voice.stt import FasterWhisperSTT
from oscar.voice.tts import FallbackTTS, Pyttsx3TTS, TextToSpeech, create_tts_engine
from oscar.voice.wake_word import PushToTalkDetector, create_wake_word_detector


def test_silence_detection_stops_after_silence_timeout() -> None:
    speech_frame = np.full(1280, 0.2, dtype=np.float32)
    silent_frame = np.zeros(1280, dtype=np.float32)
    # 2 frames of speech followed by 25 frames of silence (2.0s at 0.08s/frame)
    frames = [speech_frame, speech_frame] + [silent_frame] * 25

    res = record_with_silence_detection(
        iter(frames),
        sample_rate=16000,
        silence_timeout_seconds=0.8,
        frame_duration_seconds=0.08,
    )
    assert res.has_speech is True
    # Should stop soon after 0.8s (10 frames) rather than consuming all 25 silent frames.
    assert len(res.audio) < 1280 * 20


def test_silence_detection_returns_no_speech_when_silent() -> None:
    silent_frame = np.zeros(1280, dtype=np.float32)
    res = record_with_silence_detection(
        iter([silent_frame] * 20),
        sample_rate=16000,
        initial_wait_seconds=0.5,
        frame_duration_seconds=0.08,
    )
    assert res.has_speech is False
    assert res.audio.size == 0


def test_streaming_vad_emits_levels_and_partial_chunks_while_speaking() -> None:
    speech_frame = np.full(1280, 0.25, dtype=np.float32)
    silent_frame = np.zeros(1280, dtype=np.float32)
    frames = [silent_frame, silent_frame] + [speech_frame] * 12 + [silent_frame] * 12

    levels: list[float] = []
    chunks: list[int] = []

    res = record_with_silence_detection(
        iter(frames),
        sample_rate=16000,
        silence_timeout_seconds=0.5,
        initial_wait_seconds=None,
        frame_duration_seconds=0.08,
        partial_interval_seconds=0.35,
        on_level=levels.append,
        on_speech_chunk=lambda buf: chunks.append(len(buf)),
    )
    assert res.has_speech is True
    assert len(levels) > 0
    assert max(levels) > 0.5
    assert len(chunks) >= 2


def test_wake_word_falls_back_to_push_to_talk_without_custom_model() -> None:
    settings = VoiceSettings(use_push_to_talk=False, wake_word_model_path="")
    detector = create_wake_word_detector(settings)
    assert isinstance(detector, PushToTalkDetector)
    assert detector.mode_name == "push_to_talk"

    ptt = PushToTalkDetector(input_fn=lambda _prompt: "")
    latency = ptt.wait_for_wake_word()
    assert latency >= 0.0


def test_faster_whisper_stt_with_mock_model() -> None:
    class FakeWhisperModel:
        def transcribe(self, audio: np.ndarray, **_kwargs: Any):
            assert audio.dtype == np.float32
            return [SimpleNamespace(text=" turn on "), SimpleNamespace(text="the light ")], None

    stt = FasterWhisperSTT(model=FakeWhisperModel())
    pcm = (np.ones(1600) * 1000).astype(np.int16)
    text = stt.transcribe(pcm, sample_rate=16000)
    assert text == "turn on the light"


def test_tts_falls_back_to_pyttsx3_when_piper_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    spoken: list[str] = []

    class BrokenPiper(TextToSpeech):
        @property
        def engine_name(self) -> str:
            return "piper"

        def speak(self, text: str) -> None:
            raise VoiceError("piper binary missing")

    class FakePyttsx3Engine:
        def say(self, text: str) -> None:
            spoken.append(text)

        def runAndWait(self) -> None:
            pass

    fallback = Pyttsx3TTS(engine=FakePyttsx3Engine())
    tts = FallbackTTS(primary=BrokenPiper(), fallback=fallback)

    tts.speak("Hello OSCAR")
    assert spoken == ["Hello OSCAR"]
    assert tts.engine_name == "pyttsx3"


def test_create_tts_engine_falls_back_when_piper_model_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakePyttsx3Engine:
        def say(self, _text: str) -> None:
            pass

        def runAndWait(self) -> None:
            pass

    monkeypatch.setattr("oscar.voice.tts.Pyttsx3TTS.__init__", lambda self, engine=None: setattr(self, "_engine", FakePyttsx3Engine()) or setattr(self, "_lock", __import__("threading").Lock()))
    settings = VoiceSettings(tts_engine="piper", piper_model_path="nonexistent_model.onnx")
    tts = create_tts_engine(settings)
    assert tts.engine_name == "pyttsx3"


def test_pyttsx3_prefers_male_voice_and_clear_rate() -> None:
    props: dict[str, Any] = {}
    voices = [
        SimpleNamespace(id="v_female", name="Microsoft Zira Desktop", gender="Female"),
        SimpleNamespace(id="v_male", name="Microsoft David Desktop", gender="Male"),
    ]

    class FakeEngine:
        def getProperty(self, key: str):
            return voices if key == "voices" else None

        def setProperty(self, key: str, value: Any) -> None:
            props[key] = value

    Pyttsx3TTS._configure_clear_male_voice(FakeEngine())
    assert props["rate"] == 168
    assert props["voice"] == "v_male"


def test_detect_script_language_and_multilingual_piper_routing() -> None:
    from oscar.voice.tts import MultiLingualPiperTTS, detect_script_language

    assert detect_script_language("Hello Oscar") == "en"
    assert detect_script_language("नमस्ते ऑस्कर") == "hi"
    assert detect_script_language("നമസ്കാരം ഓസ്കാർ") == "ml"
    assert detect_script_language("வணக்கம் ஆஸ்கார்") == "ta"

    spoken: list[tuple[str, str]] = []

    class FakeVoice(TextToSpeech):
        def __init__(self, tag: str) -> None:
            self._tag = tag

        @property
        def engine_name(self) -> str:
            return "piper"

        def speak(self, text: str) -> None:
            spoken.append((self._tag, text))

    multi = MultiLingualPiperTTS(
        {
            "en": FakeVoice("en"),
            "hi": FakeVoice("hi"),
            "ml": FakeVoice("ml"),
            "ta": FakeVoice("ta"),
        }
    )
    multi.speak("Time is 8 AM")
    multi.speak("नमस्ते")
    multi.speak("നമസ്കാരം")
    multi.speak("வணக்கம்")
    assert spoken == [
        ("en", "Time is 8 AM"),
        ("hi", "नमस्ते"),
        ("ml", "നമസ്കാരം"),
        ("ta", "வணக்கம்"),
    ]


def test_hybrid_stt_and_audio_normalization() -> None:
    from oscar.voice.stt import HybridSTT, SpeechToText, normalize_audio_for_stt

    quiet = np.full(1600, 0.02, dtype=np.float32)
    quiet[0] = -0.02
    boosted = normalize_audio_for_stt(quiet, 16000)
    assert float(np.max(np.abs(boosted))) > 0.2

    class FakeSTT(SpeechToText):
        def __init__(self, output: str) -> None:
            self._output = output

        def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
            return self._output

    state = {"online": True}
    hybrid = HybridSTT(
        primary=FakeSTT("cloud-en-hi-ml"),
        fallback=FakeSTT("local-whisper"),
        connectivity_check=lambda: state["online"],
        cache_ttl_seconds=0.0,
    )
    assert hybrid.transcribe(quiet, 16000) == "cloud-en-hi-ml"
    state["online"] = False
    assert hybrid.transcribe(quiet, 16000) == "local-whisper"
    assert hybrid.transcribe_partial(quiet, 16000) == "local-whisper"
