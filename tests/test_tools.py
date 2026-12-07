"""Tests for tool auto-discovery, schema validation, and built-in tools."""

from __future__ import annotations

import threading
from typing import Any

import httpx
import pytest

from oscar.core.errors import ToolValidationError
from oscar.safety.untrusted import contains_untrusted_data
from oscar.tools.home_mock import MockHomeTool
from oscar.tools.registry import ToolRegistry
from oscar.tools.timer_tool import TimerTool
from oscar.tools.web_search import WebSearchTool


def test_registry_discovers_all_builtin_tools() -> None:
    registry = ToolRegistry()
    discovered = registry.discover()
    assert set(discovered) == {
        "get_time_and_date",
        "mock_home_control",
        "set_timer",
        "web_search_summary",
    }


def test_registry_validates_arguments() -> None:
    registry = ToolRegistry()
    registry.discover()

    with pytest.raises(ToolValidationError):
        registry.validate_arguments("mock_home_control", {"device": "toaster", "action": "on"})

    with pytest.raises(ToolValidationError):
        registry.validate_arguments("mock_home_control", {"device": "light"})

    with pytest.raises(ToolValidationError):
        registry.validate_arguments("set_timer", {"duration_seconds": -5})


def test_mock_home_tool_updates_state_and_marks_simulated() -> None:
    tool = MockHomeTool()
    assert tool.get_state() == {"light": "off", "fan": "off"}

    result = tool.execute(device="light", action="on")
    assert result.success is True
    assert "(simulated)" in result.output
    assert result.data["mock"] is True
    assert result.data["mqtt_topic"] == "oscar/home/light/set"
    assert tool.get_state()["light"] == "on"


def test_timer_tool_runs_non_blocking_and_notifies() -> None:
    fired = threading.Event()
    messages: list[str] = []

    def on_done(msg: str) -> None:
        messages.append(msg)
        fired.set()

    timer = TimerTool(on_complete=on_done)
    result = timer.execute(duration_seconds=1, label="tea")
    assert result.success is True
    assert "Timer set" in result.output
    assert fired.wait(timeout=3.0)
    assert messages == ["Your tea timer is up."]


def test_web_search_marks_result_untrusted(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_fetch(self: WebSearchTool, query: str) -> str:
        return f"Python is a programming language ({query})."

    monkeypatch.setattr(WebSearchTool, "_fetch_summary", fake_fetch)
    tool = WebSearchTool()
    result = tool.execute(query="Python")
    assert result.success is True
    assert result.untrusted is True
    assert contains_untrusted_data(result.output)


def test_web_search_handles_timeout_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_fetch(self: WebSearchTool, _query: str) -> str:
        raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(WebSearchTool, "_fetch_summary", fake_fetch)
    tool = WebSearchTool()
    result = tool.execute(query="Python")
    assert result.success is False
    assert result.error == "timeout"
