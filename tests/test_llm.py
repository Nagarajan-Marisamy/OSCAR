"""Tests for LLM providers: mock, Gemini error/retry handling, and stubs."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from oscar.core.errors import ConfigError, LLMNetworkError, LLMRateLimitError
from oscar.llm.gemini import GeminiLLMProvider
from oscar.llm.groq_stub import GroqLLMProvider
from oscar.llm.mock import MockLLMProvider
from oscar.llm.ollama_stub import OllamaLLMProvider


def test_mock_llm_home_and_time_commands() -> None:
    mock = MockLLMProvider()

    resp_light = mock.chat([{"role": "user", "content": "turn on the light"}])
    assert len(resp_light.tool_calls) == 1
    assert resp_light.tool_calls[0].name == "mock_home_control"
    assert resp_light.tool_calls[0].arguments == {"device": "light", "action": "on"}

    resp_time = mock.chat([{"role": "user", "content": "what time is it"}])
    assert len(resp_time.tool_calls) == 1
    assert resp_time.tool_calls[0].name == "get_time_and_date"


def test_stubs_raise_not_implemented() -> None:
    with pytest.raises(NotImplementedError):
        GroqLLMProvider().chat([{"role": "user", "content": "hi"}])
    with pytest.raises(NotImplementedError):
        OllamaLLMProvider().chat([{"role": "user", "content": "hi"}])


def test_gemini_requires_api_key_without_injected_client() -> None:
    with pytest.raises(ConfigError):
        GeminiLLMProvider(api_key="", model="gemini-2.5-flash")


def test_gemini_retries_once_on_429_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("oscar.llm.gemini.time.sleep", lambda _s: None)

    calls = {"count": 0}

    class FakeModels:
        def generate_content(self, **_kwargs: Any) -> Any:
            calls["count"] += 1
            if calls["count"] == 1:
                raise RuntimeError("HTTP 429 RESOURCE_EXHAUSTED")
            return SimpleNamespace(text="It is sunny today.", function_calls=[])

    fake_client = SimpleNamespace(models=FakeModels())
    provider = GeminiLLMProvider(
        api_key="dummy-key",
        model="gemini-2.5-flash",
        retry_delay_seconds=0.01,
        client=fake_client,
    )

    resp = provider.chat([{"role": "user", "content": "How is the weather?"}])
    assert calls["count"] == 2
    assert resp.text == "It is sunny today."


def test_gemini_raises_rate_limit_after_retry_exhausted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("oscar.llm.gemini.time.sleep", lambda _s: None)

    class Always429Models:
        def generate_content(self, **_kwargs: Any) -> Any:
            raise RuntimeError("429 Too Many Requests")

    provider = GeminiLLMProvider(
        api_key="dummy-key",
        model="gemini-2.5-flash",
        retry_delay_seconds=0.01,
        client=SimpleNamespace(models=Always429Models()),
    )

    with pytest.raises(LLMRateLimitError):
        provider.chat([{"role": "user", "content": "hi"}])


def test_gemini_retries_once_on_network_error_then_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("oscar.llm.gemini.time.sleep", lambda _s: None)

    calls = {"count": 0}

    class TimeoutModels:
        def generate_content(self, **_kwargs: Any) -> Any:
            calls["count"] += 1
            raise TimeoutError("Connection timed out")

    provider = GeminiLLMProvider(
        api_key="dummy-key",
        model="gemini-2.5-flash",
        retry_delay_seconds=0.01,
        client=SimpleNamespace(models=TimeoutModels()),
    )

    with pytest.raises(LLMNetworkError):
        provider.chat([{"role": "user", "content": "hi"}])
    assert calls["count"] == 2
