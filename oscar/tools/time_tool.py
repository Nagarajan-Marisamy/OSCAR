"""Built-in tool for reporting the current local date and time."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from oscar.tools.base import RiskLevel, Tool, ToolResult


class TimeTool(Tool):
    """Returns the current local time and calendar date."""

    name = "get_time_and_date"
    description = "Get the current local time and date."
    risk_level = RiskLevel.LOW
    parameters = {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }

    def execute(self, **kwargs: Any) -> ToolResult:
        now = datetime.now()
        # Format time cleanly for spoken output (avoid leading zeros like 07:05).
        hour = now.strftime("%I").lstrip("0") or "12"
        minute = now.strftime("%M")
        ampm = now.strftime("%p")
        date_str = now.strftime("%A, %B %d, %Y").replace(" 0", " ")
        spoken = f"It is {hour}:{minute} {ampm} on {date_str}."
        return ToolResult(
            success=True,
            output=spoken,
            data={"iso": now.isoformat(), "time": f"{hour}:{minute} {ampm}", "date": date_str},
            direct_reply=True,
        )
