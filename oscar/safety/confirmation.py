"""Spoken and text-mode yes/no confirmation handler.

Any timeout, silence, or unclear response counts strictly as NO (fail-closed)
so ambiguous audio never triggers a side-effecting tool.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Callable

logger = logging.getLogger(__name__)

_AFFIRMATIVE_WORDS = {"yes", "yeah", "yep", "sure", "confirm", "ok", "okay", "affirmative", "do it"}
_NEGATIVE_WORDS = {"no", "nope", "nah", "cancel", "stop", "deny", "negative", "dont", "don't"}


@dataclass(frozen=True)
class ConfirmationResult:
    """Outcome of asking the user to confirm a tool call."""

    confirmed: bool
    answer: str
    prompt: str


def build_confirmation_prompt(tool_name: str, arguments: dict[str, Any]) -> str:
    """Build a short, natural spoken yes/no confirmation question."""
    if tool_name == "mock_home_control":
        device = arguments.get("device", "device")
        action = arguments.get("action", "change")
        return f"Turn {action} the {device}, yes or no?"
    if tool_name == "open_application":
        app = arguments.get("app_name", "application")
        return f"Open {app}, yes or no?"
    if tool_name == "open_website":
        url = arguments.get("url", "website")
        return f"Open {url}, yes or no?"
    if tool_name == "create_office_document":
        ftype = arguments.get("file_type", "document")
        fname = arguments.get("filename", "file")
        return f"Create {ftype} file {fname}, yes or no?"

    readable_name = tool_name.replace("_", " ")
    return f"Allow {readable_name}, yes or no?"


def parse_yes_no(response_text: str | None) -> tuple[bool, str]:
    """Parse a spoken or typed confirmation response.

    Returns:
        Tuple of ``(confirmed, normalized_label)``. Unclear or empty responses
        always return ``(False, "unclear")`` or ``(False, "no_response")``.
    """
    if response_text is None:
        return False, "no_response"

    cleaned = re.sub(r"[^\w\s']", " ", response_text.lower()).strip()
    if not cleaned:
        return False, "no_response"

    if cleaned in _AFFIRMATIVE_WORDS:
        return True, "yes"
    if cleaned in _NEGATIVE_WORDS:
        return False, "no"

    tokens = set(cleaned.split())
    has_yes = bool(tokens & _AFFIRMATIVE_WORDS)
    has_no = bool(tokens & _NEGATIVE_WORDS)

    # Reject mixed/contradictory replies like "yes no" as unclear -> NO.
    if has_yes and not has_no:
        return True, "yes"
    if has_no and not has_yes:
        return False, "no"

    return False, "unclear"


class ConfirmationHandler:
    """Coordinates prompting the user and waiting for a yes/no response."""

    def __init__(
        self,
        prompt_fn: Callable[[str], None],
        listen_fn: Callable[[float], str | None],
        timeout_seconds: float = 10.0,
    ) -> None:
        self._prompt_fn = prompt_fn
        self._listen_fn = listen_fn
        self._timeout_seconds = timeout_seconds

    def request_confirmation(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> ConfirmationResult:
        """Ask the user for confirmation and return a fail-closed ``ConfirmationResult``."""
        question = build_confirmation_prompt(tool_name, arguments)
        try:
            self._prompt_fn(question)
        except Exception:  # noqa: BLE001
            logger.exception("Failed to deliver confirmation prompt; denying by default.")
            return ConfirmationResult(confirmed=False, answer="prompt_error", prompt=question)

        try:
            raw_reply = self._listen_fn(self._timeout_seconds)
        except TimeoutError:
            logger.info("Confirmation timed out after %.1fs; treating as NO.", self._timeout_seconds)
            return ConfirmationResult(confirmed=False, answer="timeout", prompt=question)
        except Exception:  # noqa: BLE001
            logger.exception("Error listening for confirmation; treating as NO.")
            return ConfirmationResult(confirmed=False, answer="listen_error", prompt=question)

        confirmed, label = parse_yes_no(raw_reply)
        logger.info(
            "Confirmation for '%s': confirmed=%s label=%s",
            tool_name,
            confirmed,
            label,
        )
        return ConfirmationResult(confirmed=confirmed, answer=label, prompt=question)
