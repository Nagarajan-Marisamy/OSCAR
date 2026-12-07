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


def test_gemini_strips_additional_properties_and_preserves_thought_signature() -> None:
    from google.genai import types

    schema = {
        "type": "object",
        "properties": {"device": {"type": "string"}},
        "required": ["device"],
        "additionalProperties": False,
    }
    cleaned = GeminiLLMProvider._clean_schema_for_gemini(schema)
    assert cleaned is not None
    assert "additionalProperties" not in cleaned

    built_tools = GeminiLLMProvider._build_tools(
        [{"name": "mock_home_control", "description": "test", "parameters": schema}],
        types,
    )
    assert len(built_tools) == 1

    sig = b"sig-123"
    fake_part = SimpleNamespace(
        function_call=SimpleNamespace(name="get_time_and_date", args={}),
        thought_signature=sig,
    )
    fake_response = SimpleNamespace(
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=[fake_part]))],
        function_calls=[],
        text=None,
    )
    provider = GeminiLLMProvider(
        api_key="dummy-key",
        model="gemini-3.5-flash-lite",
        client=SimpleNamespace(),
    )
    parsed = provider._parse_response(fake_response)
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].thought_signature == sig

    _, contents = provider._build_contents(
        [
            {"role": "user", "content": "time"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "gemini_call_1",
                        "name": "get_time_and_date",
                        "arguments": {},
                        "thought_signature": sig,
                    }
                ],
            },
            {"role": "tool", "tool_name": "get_time_and_date", "content": "It is 8:00 AM."},
        ],
        types,
    )
    assert contents[1].parts[0].thought_signature == sig


def test_auto_llm_switches_between_online_and_offline() -> None:
    from oscar.llm.auto import AutoLLMProvider
    from oscar.llm.base import LLMProvider, LLMResponse

    state = {"online": True, "fail_primary": False}

    class FakeOnline(LLMProvider):
        @property
        def provider_name(self) -> str:
            return "gemini"

        def chat(self, messages, tools=None) -> LLMResponse:
            if state["fail_primary"]:
                raise LLMNetworkError("connection lost")
            return LLMResponse(text="Online reply.", provider="gemini")

    auto = AutoLLMProvider(
        primary=FakeOnline(),
        fallback=MockLLMProvider(),
        connectivity_check=lambda: state["online"],
        cache_ttl_seconds=0.0,
    )

    r1 = auto.chat([{"role": "user", "content": "hello"}])
    assert r1.provider == "gemini"
    assert auto.is_online is True

    # Internet disconnects -> switches cleanly to offline mock
    state["online"] = False
    r2 = auto.chat([{"role": "user", "content": "hello"}])
    assert r2.provider == "mock"
    assert auto.is_online is False

    # Internet returns -> switches back to online
    state["online"] = True
    r3 = auto.chat([{"role": "user", "content": "hello"}])
    assert r3.provider == "gemini"
    assert auto.is_online is True

    # Online call fails mid-request -> falls back for that turn
    state["fail_primary"] = True
    r4 = auto.chat([{"role": "user", "content": "hello"}])
    assert r4.provider == "mock"
    assert auto.is_online is False
