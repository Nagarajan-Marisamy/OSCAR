"""Tests for permissions, confirmation yes/no/timeout, and JSONL audit log."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from oscar.safety.audit import AuditLogger
from oscar.safety.confirmation import ConfirmationHandler
from oscar.safety.permissions import PermissionAction, PermissionManager
from oscar.tools.base import RiskLevel, Tool, ToolResult


class _DummyTool(Tool):
    parameters = {"type": "object", "properties": {}}

    def __init__(self, name: str, risk_level: RiskLevel) -> None:
        self.name = name
        self.description = f"Dummy {name}"
        self.risk_level = risk_level

    def execute(self, **kwargs: Any) -> ToolResult:
        return ToolResult(success=True, output="ok")


def test_permissions_for_all_risk_levels() -> None:
    low_tool = _DummyTool("low_tool", RiskLevel.LOW)
    med_tool = _DummyTool("mock_home_control", RiskLevel.MEDIUM)
    high_tool = _DummyTool("danger_tool", RiskLevel.HIGH)

    strict_pm = PermissionManager(allow_high_risk=False, trusted_medium_tools=[])
    assert strict_pm.check(low_tool).action == PermissionAction.ALLOW
    assert strict_pm.check(med_tool).action == PermissionAction.CONFIRM
    assert strict_pm.check(high_tool).action == PermissionAction.DENY

    relaxed_pm = PermissionManager(
        allow_high_risk=True,
        trusted_medium_tools=["mock_home_control"],
    )
    assert relaxed_pm.check(med_tool).action == PermissionAction.ALLOW
    assert relaxed_pm.check(high_tool).action == PermissionAction.CONFIRM


def test_confirmation_yes_no_unclear_and_timeout() -> None:
    prompts: list[str] = []

    yes_handler = ConfirmationHandler(
        prompt_fn=prompts.append,
        listen_fn=lambda _t: "Yes, please",
    )
    res_yes = yes_handler.request_confirmation("mock_home_control", {"device": "light", "action": "on"})
    assert res_yes.confirmed is True
    assert res_yes.answer == "yes"
    assert "Turn on the light, yes or no?" in prompts[0]

    no_handler = ConfirmationHandler(prompt_fn=lambda _p: None, listen_fn=lambda _t: "no")
    assert no_handler.request_confirmation("mock_home_control", {}).confirmed is False

    unclear_handler = ConfirmationHandler(prompt_fn=lambda _p: None, listen_fn=lambda _t: "maybe later")
    res_unclear = unclear_handler.request_confirmation("mock_home_control", {})
    assert res_unclear.confirmed is False
    assert res_unclear.answer == "unclear"

    def raise_timeout(_t: float) -> str | None:
        raise TimeoutError("timed out")

    timeout_handler = ConfirmationHandler(prompt_fn=lambda _p: None, listen_fn=raise_timeout)
    res_timeout = timeout_handler.request_confirmation("mock_home_control", {})
    assert res_timeout.confirmed is False
    assert res_timeout.answer == "timeout"


def test_audit_logger_writes_jsonl_and_redacts_secrets(tmp_path: Path) -> None:
    log_file = tmp_path / "audit.jsonl"
    secret = "SUPER_SECRET_KEY_ABC"
    audit = AuditLogger(log_path=log_file, secrets_to_redact=[secret])

    audit.record(
        transcript=f"search using {secret}",
        chosen_tool="web_search_summary",
        arguments={"query": "weather", "api_key": secret},
        risk_level="LOW",
        confirmation_needed=False,
        confirmation_answer="not_required",
        result={"success": True, "output": "Sunny", "error": None},
        llm_provider="mock",
    )

    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["chosen_tool"] == "web_search_summary"
    assert parsed["llm_provider"] == "mock"
    assert parsed["arguments"]["api_key"] == "[REDACTED]"
    assert secret not in lines[0]
