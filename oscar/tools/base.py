"""Base classes and risk levels for OSCAR tools."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class RiskLevel(str, Enum):
    """Security risk classification governing tool execution permissions."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


@dataclass
class ToolResult:
    """Standardized output returned by every tool execution."""

    success: bool
    output: str
    data: dict[str, Any] = field(default_factory=dict)
    untrusted: bool = False
    error: str | None = None
    # When True and safe, the agent can speak ``output`` directly without a 2nd LLM call.
    direct_reply: bool = False


class Tool(ABC):
    """Abstract base class that all auto-discovered OSCAR tools must subclass.

    Subclasses should be instantiable with no required constructor arguments so
    ``ToolRegistry.discover()`` can register them automatically from ``oscar/tools/``.
    """

    name: str
    description: str
    parameters: dict[str, Any]
    risk_level: RiskLevel = RiskLevel.LOW

    @abstractmethod
    def execute(self, **kwargs: Any) -> ToolResult:
        """Execute the tool with validated keyword arguments."""

    def to_llm_schema(self) -> dict[str, Any]:
        """Return the tool metadata formatted for LLM function calling."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }
