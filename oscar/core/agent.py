"""Core agent loop connecting user input, LLM, safety checks, tools, and audit logs."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Any

from oscar.core.errors import (
    LLMError,
    LLMNetworkError,
    LLMRateLimitError,
    OscarError,
    ToolError,
    ToolValidationError,
)
from oscar.core.state import ConversationState
from oscar.llm.base import LLMProvider, LLMResponse, ToolCall
from oscar.safety.audit import AuditLogger
from oscar.safety.confirmation import ConfirmationHandler
from oscar.safety.permissions import PermissionAction, PermissionManager
from oscar.safety.untrusted import contains_untrusted_data, wrap_untrusted_text
from oscar.tools.base import ToolResult
from oscar.tools.registry import ToolRegistry
from oscar.tools.timer_tool import TimerTool

logger = logging.getLogger(__name__)

_STOP_COMMANDS = {"stop", "cancel", "nevermind", "never mind"}
_EXIT_COMMANDS = {"goodbye", "bye", "exit", "quit"}
_BUSY_MESSAGE = "The AI service is busy right now, please try again in a moment."


@dataclass
class AgentTurnResult:
    """Result of processing one user turn through ``OscarAgent``."""

    reply: str
    should_exit: bool = False
    llm_seconds: float = 0.0
    tool_seconds: float = 0.0
    tool_calls_executed: int = 0


class OscarAgent:
    """Coordinates conversation state, LLM inference, safety checks, and tool execution."""

    def __init__(
        self,
        llm: LLMProvider,
        registry: ToolRegistry,
        permissions: PermissionManager,
        confirmation: ConfirmationHandler,
        audit: AuditLogger,
        state: ConversationState | None = None,
        max_tool_calls_per_request: int = 3,
    ) -> None:
        self._llm = llm
        self._registry = registry
        self._permissions = permissions
        self._confirmation = confirmation
        self._audit = audit
        self._state = state or ConversationState()
        self._max_tool_calls = max(1, max_tool_calls_per_request)

    @property
    def state(self) -> ConversationState:
        """Expose conversation state for inspection or testing."""
        return self._state

    def handle_input(self, user_text: str) -> AgentTurnResult:
        """Process one user utterance or typed command without ever raising."""
        cleaned = user_text.strip()
        if not cleaned:
            return AgentTurnResult(reply="I didn't catch that, please say it again.")

        normalized = re.sub(r"[^\w\s]", "", cleaned.lower()).strip()

        if normalized in _EXIT_COMMANDS:
            self._cancel_timers()
            return AgentTurnResult(reply="Goodbye.", should_exit=True)

        if normalized in _STOP_COMMANDS:
            cancelled = self._cancel_timers()
            if cancelled:
                return AgentTurnResult(reply="Cancelled active timers.")
            return AgentTurnResult(reply="Cancelled.")

        self._state.add_user_message(cleaned)

        llm_total = 0.0
        tool_total = 0.0
        tool_count = 0

        try:
            tool_schemas = self._registry.list_schemas()

            t0 = time.perf_counter()
            response = self._llm.chat(self._state.get_messages(), tools=tool_schemas)
            llm_total += time.perf_counter() - t0

            while response.tool_calls and tool_count < self._max_tool_calls:
                serialized_calls = [
                    {
                        "id": tc.id,
                        "name": tc.name,
                        "arguments": tc.arguments,
                        "thought_signature": tc.thought_signature,
                    }
                    for tc in response.tool_calls
                ]
                self._state.add_assistant_message(content=response.text, tool_calls=serialized_calls)

                direct_reply_text: str | None = None
                for tc in response.tool_calls:
                    if tool_count >= self._max_tool_calls:
                        logger.warning(
                            "Reached max_tool_calls_per_request (%d); skipping '%s'.",
                            self._max_tool_calls,
                            tc.name,
                        )
                        self._state.add_tool_result(
                            tool_name=tc.name,
                            tool_call_id=tc.id,
                            content="Skipped because the per-request tool call limit was reached.",
                        )
                        continue

                    tool_count += 1
                    t_tool = time.perf_counter()
                    tool_output, is_direct = self._run_single_tool_call(
                        transcript=cleaned,
                        tool_call=tc,
                    )
                    tool_total += time.perf_counter() - t_tool

                    self._state.add_tool_result(
                        tool_name=tc.name,
                        tool_call_id=tc.id,
                        content=tool_output,
                    )
                    if is_direct and len(response.tool_calls) == 1 and self._llm.provider_name == "mock":
                        direct_reply_text = tool_output

                if direct_reply_text is not None:
                    reply_text = self._finalize_reply(
                        LLMResponse(text=direct_reply_text, provider=self._llm.provider_name)
                    )
                    self._state.add_assistant_message(content=reply_text)
                    return AgentTurnResult(
                        reply=reply_text,
                        should_exit=False,
                        llm_seconds=llm_total,
                        tool_seconds=tool_total,
                        tool_calls_executed=tool_count,
                    )

                t_next = time.perf_counter()
                response = self._llm.chat(self._state.get_messages(), tools=tool_schemas)
                llm_total += time.perf_counter() - t_next

            reply_text = self._finalize_reply(response)
            self._state.add_assistant_message(content=reply_text)
            return AgentTurnResult(
                reply=reply_text,
                should_exit=False,
                llm_seconds=llm_total,
                tool_seconds=tool_total,
                tool_calls_executed=tool_count,
            )

        except (LLMRateLimitError, LLMNetworkError) as exc:
            logger.warning("LLM transient failure: %s", exc)
            return AgentTurnResult(
                reply=_BUSY_MESSAGE,
                llm_seconds=llm_total,
                tool_seconds=tool_total,
                tool_calls_executed=tool_count,
            )
        except LLMError as exc:
            logger.error("LLM error: %s", exc)
            return AgentTurnResult(
                reply=_BUSY_MESSAGE,
                llm_seconds=llm_total,
                tool_seconds=tool_total,
                tool_calls_executed=tool_count,
            )
        except OscarError as exc:
            logger.error("Handled OSCAR error: %s", exc)
            return AgentTurnResult(
                reply=str(exc) or "Sorry, I could not complete that request.",
                llm_seconds=llm_total,
                tool_seconds=tool_total,
                tool_calls_executed=tool_count,
            )
        except Exception:  # noqa: BLE001 - agent loop must survive unexpected errors
            logger.exception("Unexpected error in agent loop.")
            return AgentTurnResult(
                reply="Sorry, something went wrong while handling that request.",
                llm_seconds=llm_total,
                tool_seconds=tool_total,
                tool_calls_executed=tool_count,
            )

    def _run_single_tool_call(self, transcript: str, tool_call: ToolCall) -> tuple[str, bool]:
        """Validate, permission-check, optionally confirm, execute, and audit one tool call."""
        tool = self._registry.get(tool_call.name)
        if tool is None:
            msg = f"Unknown tool '{tool_call.name}'."
            self._audit.record(
                transcript=transcript,
                chosen_tool=tool_call.name,
                arguments=tool_call.arguments,
                risk_level="UNKNOWN",
                confirmation_needed=False,
                confirmation_answer="unknown_tool",
                result={"success": False, "output": msg, "error": "unknown_tool"},
                llm_provider=self._llm.provider_name,
            )
            return msg, False

        risk = tool.risk_level.value

        # Step 1: Validate arguments against JSON schema before permission/execution.
        try:
            validated_args = self._registry.validate_arguments(tool.name, tool_call.arguments)
        except ToolValidationError as exc:
            msg = str(exc)
            self._audit.record(
                transcript=transcript,
                chosen_tool=tool.name,
                arguments=tool_call.arguments,
                risk_level=risk,
                confirmation_needed=False,
                confirmation_answer="validation_failed",
                result={"success": False, "output": msg, "error": "validation_error"},
                llm_provider=self._llm.provider_name,
            )
            return msg, False

        # Step 2: Evaluate risk-based permission policy.
        decision = self._permissions.check(tool)
        if decision.action == PermissionAction.DENY:
            msg = f"Blocked by safety policy: {decision.reason}"
            self._audit.record(
                transcript=transcript,
                chosen_tool=tool.name,
                arguments=validated_args,
                risk_level=risk,
                confirmation_needed=False,
                confirmation_answer="denied_by_policy",
                result={"success": False, "output": msg, "error": "permission_denied"},
                llm_provider=self._llm.provider_name,
            )
            return msg, False

        confirmation_needed = decision.action == PermissionAction.CONFIRM
        confirmation_answer = "not_required"

        # Step 3: Ask for spoken/text confirmation when required.
        if confirmation_needed:
            conf_result = self._confirmation.request_confirmation(tool.name, validated_args)
            confirmation_answer = conf_result.answer
            if not conf_result.confirmed:
                msg = "Action cancelled because confirmation was not given."
                self._audit.record(
                    transcript=transcript,
                    chosen_tool=tool.name,
                    arguments=validated_args,
                    risk_level=risk,
                    confirmation_needed=True,
                    confirmation_answer=confirmation_answer,
                    result={"success": False, "output": msg, "error": "confirmation_declined"},
                    llm_provider=self._llm.provider_name,
                )
                return msg, True

        # Step 4: Execute the tool safely.
        try:
            tool_result: ToolResult = tool.execute(**validated_args)
        except ToolValidationError as exc:
            msg = str(exc)
            self._audit.record(
                transcript=transcript,
                chosen_tool=tool.name,
                arguments=validated_args,
                risk_level=risk,
                confirmation_needed=confirmation_needed,
                confirmation_answer=confirmation_answer,
                result={"success": False, "output": msg, "error": "validation_error"},
                llm_provider=self._llm.provider_name,
            )
            return msg, False
        except ToolError as exc:
            msg = str(exc)
            self._audit.record(
                transcript=transcript,
                chosen_tool=tool.name,
                arguments=validated_args,
                risk_level=risk,
                confirmation_needed=confirmation_needed,
                confirmation_answer=confirmation_answer,
                result={"success": False, "output": msg, "error": "tool_error"},
                llm_provider=self._llm.provider_name,
            )
            return msg, False
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unhandled exception inside tool '%s'.", tool.name)
            msg = f"The {tool.name} tool failed unexpectedly."
            self._audit.record(
                transcript=transcript,
                chosen_tool=tool.name,
                arguments=validated_args,
                risk_level=risk,
                confirmation_needed=confirmation_needed,
                confirmation_answer=confirmation_answer,
                result={"success": False, "output": msg, "error": type(exc).__name__},
                llm_provider=self._llm.provider_name,
            )
            return msg, False

        output_for_llm = tool_result.output
        if tool_result.untrusted and not contains_untrusted_data(output_for_llm):
            output_for_llm = wrap_untrusted_text(output_for_llm, source=tool.name)

        self._audit.record(
            transcript=transcript,
            chosen_tool=tool.name,
            arguments=validated_args,
            risk_level=risk,
            confirmation_needed=confirmation_needed,
            confirmation_answer=confirmation_answer,
            result={
                "success": tool_result.success,
                "output": tool_result.output,
                "error": tool_result.error,
            },
            llm_provider=self._llm.provider_name,
        )
        can_direct_reply = bool(tool_result.direct_reply and not tool_result.untrusted)
        return output_for_llm, can_direct_reply

    def _finalize_reply(self, response: LLMResponse) -> str:
        text = (response.text or "").strip()
        if not text:
            return "Done."
        # Strip accidental markdown formatting so replies stay clean for TTS.
        text = re.sub(r"[`*_#]+", "", text)
        text = " ".join(text.split())
        return text

    def _cancel_timers(self) -> int:
        timer_tool = self._registry.get("set_timer")
        if isinstance(timer_tool, TimerTool):
            return timer_tool.cancel_all()
        return 0
