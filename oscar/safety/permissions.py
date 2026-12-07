"""Risk-based permission policy evaluated before every tool execution."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable

from oscar.tools.base import RiskLevel, Tool


class PermissionAction(str, Enum):
    """Decision returned by ``PermissionManager.check``."""

    ALLOW = "ALLOW"
    CONFIRM = "CONFIRM"
    DENY = "DENY"


@dataclass(frozen=True)
class PermissionDecision:
    """Result of evaluating a tool against OSCAR's safety policy."""

    action: PermissionAction
    reason: str


class PermissionManager:
    """Evaluates whether a tool call may run, requires confirmation, or is denied."""

    def __init__(
        self,
        allow_high_risk: bool = False,
        trusted_medium_tools: Iterable[str] | None = None,
    ) -> None:
        self._allow_high_risk = allow_high_risk
        self._trusted_medium_tools = {
            name.strip() for name in (trusted_medium_tools or []) if name.strip()
        }

    def check(self, tool: Tool) -> PermissionDecision:
        """Determine the permission action for ``tool`` based on its risk level."""
        if tool.risk_level == RiskLevel.LOW:
            return PermissionDecision(
                action=PermissionAction.ALLOW,
                reason="LOW risk tools are allowed immediately.",
            )

        if tool.risk_level == RiskLevel.MEDIUM:
            if tool.name in self._trusted_medium_tools:
                return PermissionDecision(
                    action=PermissionAction.ALLOW,
                    reason=f"MEDIUM risk tool '{tool.name}' is marked trusted in config.",
                )
            return PermissionDecision(
                action=PermissionAction.CONFIRM,
                reason=f"MEDIUM risk tool '{tool.name}' requires user confirmation.",
            )

        # HIGH risk tools are blocked unless explicitly enabled AND confirmed.
        if not self._allow_high_risk:
            return PermissionDecision(
                action=PermissionAction.DENY,
                reason="HIGH risk tools are disabled by safety policy.",
            )

        return PermissionDecision(
            action=PermissionAction.CONFIRM,
            reason=f"HIGH risk tool '{tool.name}' requires explicit user confirmation.",
        )
