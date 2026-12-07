"""Non-blocking background timer tool with spoken/callback alerts."""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable

from oscar.core.errors import ToolValidationError
from oscar.tools.base import RiskLevel, Tool, ToolResult

logger = logging.getLogger(__name__)


class TimerTool(Tool):
    """Sets a non-blocking background timer that triggers a callback when finished."""

    name = "set_timer"
    description = "Set a non-blocking countdown timer for a number of seconds."
    risk_level = RiskLevel.LOW
    parameters = {
        "type": "object",
        "properties": {
            "duration_seconds": {
                "type": "integer",
                "minimum": 1,
                "maximum": 86400,
                "description": "Duration of the timer in seconds (1 to 86400).",
            },
            "label": {
                "type": "string",
                "description": "Optional short label describing what the timer is for.",
            },
        },
        "required": ["duration_seconds"],
        "additionalProperties": False,
    }

    def __init__(self, on_complete: Callable[[str], None] | None = None) -> None:
        self._on_complete = on_complete
        self._lock = threading.Lock()
        self._active_timers: list[threading.Timer] = []

    def set_on_complete(self, callback: Callable[[str], None]) -> None:
        """Attach or replace the completion notification callback."""
        self._on_complete = callback

    def active_count(self) -> int:
        """Return the number of currently active (non-finished) timers."""
        with self._lock:
            self._active_timers = [t for t in self._active_timers if t.is_alive()]
            return len(self._active_timers)

    def cancel_all(self) -> int:
        """Cancel all running timers and return how many were cancelled."""
        with self._lock:
            cancelled = 0
            for timer in self._active_timers:
                if timer.is_alive():
                    timer.cancel()
                    cancelled += 1
            self._active_timers.clear()
            return cancelled

    def execute(self, **kwargs: Any) -> ToolResult:
        duration = kwargs.get("duration_seconds")
        if not isinstance(duration, int) or isinstance(duration, bool) or duration < 1 or duration > 86400:
            raise ToolValidationError(
                "Timer duration must be a whole number of seconds between 1 and 86400."
            )

        label = str(kwargs.get("label") or "timer").strip() or "timer"

        def _fire() -> None:
            message = f"Your {label} timer is up."
            logger.info("Timer fired: %s", message)
            if self._on_complete is not None:
                try:
                    self._on_complete(message)
                except Exception:  # noqa: BLE001
                    logger.exception("Error inside timer completion callback.")

        timer = threading.Timer(float(duration), _fire)
        timer.daemon = True
        with self._lock:
            self._active_timers.append(timer)
        timer.start()

        human_duration = self._format_duration(duration)
        return ToolResult(
            success=True,
            output=f"Timer set for {human_duration}.",
            data={"duration_seconds": duration, "label": label},
            direct_reply=True,
        )

    @staticmethod
    def _format_duration(seconds: int) -> str:
        if seconds % 60 == 0 and seconds >= 60:
            mins = seconds // 60
            return f"{mins} minute" if mins == 1 else f"{mins} minutes"
        return f"{seconds} second" if seconds == 1 else f"{seconds} seconds"
