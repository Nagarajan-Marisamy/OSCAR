"""End-to-end tests for the OscarAgent loop using the MockLLMProvider."""

from __future__ import annotations

import json
from pathlib import Path

from oscar.core.agent import OscarAgent
from oscar.core.errors import LLMRateLimitError
from oscar.core.state import ConversationState
from oscar.llm.base import LLMProvider, LLMResponse
from oscar.llm.mock import MockLLMProvider
from oscar.safety.audit import AuditLogger
from oscar.safety.confirmation import ConfirmationHandler
from oscar.safety.permissions import PermissionManager
from oscar.tools.home_mock import MockHomeTool
from oscar.tools.registry import ToolRegistry


def _build_test_agent(
    tmp_path: Path,
    confirmation_reply: str | None = "yes",
    llm: LLMProvider | None = None,
) -> tuple[OscarAgent, ToolRegistry, list[str], Path]:
    registry = ToolRegistry()
    registry.discover()
    prompts: list[str] = []
    audit_path = tmp_path / "audit.jsonl"

    agent = OscarAgent(
        llm=llm or MockLLMProvider(),
        registry=registry,
        permissions=PermissionManager(allow_high_risk=False),
        confirmation=ConfirmationHandler(
            prompt_fn=prompts.append,
            listen_fn=lambda _t: confirmation_reply,
        ),
        audit=AuditLogger(log_path=audit_path),
        state=ConversationState(max_history_turns=3),
    )
    return agent, registry, prompts, audit_path


def test_agent_end_to_end_light_on_with_confirmation(tmp_path: Path) -> None:
    agent, registry, prompts, audit_path = _build_test_agent(tmp_path, confirmation_reply="yes")
    res = agent.handle_input("turn on the light")

    assert prompts == ["Turn on the light, yes or no?"]
    assert "light on (simulated)" in res.reply
    home = registry.get("mock_home_control")
    assert isinstance(home, MockHomeTool)
    assert home.get_state()["light"] == "on"

    records = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    assert records[0]["chosen_tool"] == "mock_home_control"
    assert records[0]["confirmation_needed"] is True
    assert records[0]["confirmation_answer"] == "yes"
    assert records[0]["result"]["success"] is True


def test_agent_declines_medium_tool_when_confirmation_is_no(tmp_path: Path) -> None:
    agent, registry, _prompts, audit_path = _build_test_agent(tmp_path, confirmation_reply="no")
    res = agent.handle_input("turn on the light")

    assert "cancelled" in res.reply.lower()
    home = registry.get("mock_home_control")
    assert isinstance(home, MockHomeTool)
    assert home.get_state()["light"] == "off"

    records = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert records[0]["confirmation_answer"] == "no"
    assert records[0]["result"]["success"] is False


def test_agent_handles_time_stop_and_goodbye(tmp_path: Path) -> None:
    agent, _registry, _prompts, _audit = _build_test_agent(tmp_path)

    res_time = agent.handle_input("what time is it")
    assert res_time.tool_calls_executed == 1
    assert "It is " in res_time.reply

    res_stop = agent.handle_input("stop")
    assert res_stop.reply == "Cancelled."
    assert res_stop.should_exit is False

    res_bye = agent.handle_input("goodbye")
    assert res_bye.reply == "Goodbye."
    assert res_bye.should_exit is True


def test_agent_trims_history_to_last_n_turns(tmp_path: Path) -> None:
    agent, _registry, _prompts, _audit = _build_test_agent(tmp_path)
    for idx in range(5):
        agent.handle_input(f"hello {idx}")
    assert agent.state.turn_count() == 3


def test_agent_survives_llm_rate_limit_error(tmp_path: Path) -> None:
    class FailingLLM(LLMProvider):
        @property
        def provider_name(self) -> str:
            return "failing"

        def chat(self, messages, tools=None) -> LLMResponse:
            raise LLMRateLimitError("429")

    agent, _registry, _prompts, _audit = _build_test_agent(tmp_path, llm=FailingLLM())
    res = agent.handle_input("what time is it")
    assert "busy right now" in res.reply.lower()


def test_agent_enforces_max_tool_calls_per_request(tmp_path: Path) -> None:
    from oscar.llm.base import ToolCall

    class MultiCallLLM(LLMProvider):
        @property
        def provider_name(self) -> str:
            return "multi"

        def chat(self, messages, tools=None) -> LLMResponse:
            if messages[-1].get("role") == "tool":
                return LLMResponse(text="Checked the time.", provider="multi")
            return LLMResponse(
                tool_calls=[
                    ToolCall(id="1", name="get_time_and_date", arguments={}),
                    ToolCall(id="2", name="get_time_and_date", arguments={}),
                    ToolCall(id="3", name="get_time_and_date", arguments={}),
                ],
                provider="multi",
            )

    registry = ToolRegistry()
    registry.discover()
    agent = OscarAgent(
        llm=MultiCallLLM(),
        registry=registry,
        permissions=PermissionManager(),
        confirmation=ConfirmationHandler(prompt_fn=lambda _p: None, listen_fn=lambda _t: "yes"),
        audit=AuditLogger(log_path=tmp_path / "audit.jsonl"),
        max_tool_calls_per_request=2,
    )
    res = agent.handle_input("time check")
    assert res.tool_calls_executed == 2
    assert res.reply == "Checked the time."


def test_agent_rejects_invalid_tool_arguments_and_logs_audit(tmp_path: Path) -> None:
    from oscar.llm.base import ToolCall

    class BadArgLLM(LLMProvider):
        @property
        def provider_name(self) -> str:
            return "badarg"

        def chat(self, messages, tools=None) -> LLMResponse:
            if messages[-1].get("role") == "tool":
                return LLMResponse(text=str(messages[-1]["content"]), provider="badarg")
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="1",
                        name="mock_home_control",
                        arguments={"device": "oven", "action": "on"},
                    )
                ],
                provider="badarg",
            )

    agent, _registry, _prompts, audit_path = _build_test_agent(tmp_path, llm=BadArgLLM())
    res = agent.handle_input("turn on the oven")
    assert "invalid arguments" in res.reply.lower()
    records = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert records[0]["confirmation_answer"] == "validation_failed"
    assert records[0]["result"]["success"] is False


def test_trusted_medium_tool_skips_confirmation_and_high_risk_policy(tmp_path: Path) -> None:
    from oscar.tools.base import RiskLevel, Tool, ToolResult

    class HighRiskTool(Tool):
        name = "erase_all"
        description = "High risk test tool"
        risk_level = RiskLevel.HIGH
        parameters = {"type": "object", "properties": {}, "additionalProperties": False}

        def execute(self, **kwargs) -> ToolResult:
            return ToolResult(success=True, output="Erased.")

    class TargetedLLM(LLMProvider):
        def __init__(self, tool_name: str, args: dict) -> None:
            self._tool_name = tool_name
            self._args = args

        @property
        def provider_name(self) -> str:
            return "targeted"

        def chat(self, messages, tools=None) -> LLMResponse:
            from oscar.llm.base import ToolCall

            if messages[-1].get("role") == "tool":
                return LLMResponse(text=str(messages[-1]["content"]), provider="targeted")
            return LLMResponse(
                tool_calls=[ToolCall(id="1", name=self._tool_name, arguments=self._args)],
                provider="targeted",
            )

    registry = ToolRegistry()
    registry.discover()
    registry.register(HighRiskTool())
    prompts: list[str] = []

    agent = OscarAgent(
        llm=TargetedLLM("mock_home_control", {"device": "fan", "action": "on"}),
        registry=registry,
        permissions=PermissionManager(
            allow_high_risk=False,
            trusted_medium_tools=["mock_home_control"],
        ),
        confirmation=ConfirmationHandler(prompt_fn=prompts.append, listen_fn=lambda _t: "no"),
        audit=AuditLogger(log_path=tmp_path / "audit.jsonl"),
    )
    res_fan = agent.handle_input("fan on")
    assert "fan on (simulated)" in res_fan.reply
    assert prompts == []

    agent_high = OscarAgent(
        llm=TargetedLLM("erase_all", {}),
        registry=registry,
        permissions=PermissionManager(allow_high_risk=False),
        confirmation=ConfirmationHandler(prompt_fn=prompts.append, listen_fn=lambda _t: "yes"),
        audit=AuditLogger(log_path=tmp_path / "audit2.jsonl"),
    )
    res_high = agent_high.handle_input("erase all")
    assert "blocked by safety policy" in res_high.reply.lower()
    assert prompts == []


def test_cli_parse_args() -> None:
    from main import parse_args

    args = parse_args(["--text", "--mock-llm", "--show-latency"])
    assert args.text is True
    assert args.mock_llm is True
    assert args.show_latency is True

