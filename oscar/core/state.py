"""Conversation state management keeping only the last N user turns."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from oscar.llm.base import OSCAR_SYSTEM_PROMPT


class ConversationState:
    """Stores bounded multi-turn conversation history for the agent loop.

    History is trimmed at ``user``-message boundaries so that an assistant tool-call
    message and its corresponding ``tool`` result message are never separated.
    """

    def __init__(
        self,
        max_history_turns: int = 10,
        system_prompt: str = OSCAR_SYSTEM_PROMPT,
    ) -> None:
        if max_history_turns < 1:
            raise ValueError("max_history_turns must be at least 1.")
        self._max_history_turns = max_history_turns
        self._system_prompt = system_prompt
        self._messages: list[dict[str, Any]] = []

    def add_user_message(self, content: str) -> None:
        """Append a user utterance and trim older turns if needed."""
        self._messages.append({"role": "user", "content": content})
        self._trim()

    def add_assistant_message(
        self,
        content: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> None:
        """Append an assistant text reply and/or requested tool calls."""
        msg: dict[str, Any] = {"role": "assistant", "content": content or ""}
        if tool_calls:
            msg["tool_calls"] = deepcopy(tool_calls)
        self._messages.append(msg)

    def add_tool_result(self, tool_name: str, content: str, tool_call_id: str = "") -> None:
        """Append a tool execution outcome linked to a preceding tool call."""
        self._messages.append(
            {
                "role": "tool",
                "tool_name": tool_name,
                "tool_call_id": tool_call_id,
                "content": content,
            }
        )

    def clear(self) -> None:
        """Reset conversation history."""
        self._messages.clear()

    def get_messages(self) -> list[dict[str, Any]]:
        """Return the system message followed by the bounded conversation history."""
        return [{"role": "system", "content": self._system_prompt}, *deepcopy(self._messages)]

    def turn_count(self) -> int:
        """Return the number of user turns currently retained."""
        return sum(1 for msg in self._messages if msg.get("role") == "user")

    def _trim(self) -> None:
        user_indices = [
            idx for idx, msg in enumerate(self._messages) if msg.get("role") == "user"
        ]
        if len(user_indices) <= self._max_history_turns:
            return
        cut_index = user_indices[-self._max_history_turns]
        self._messages = self._messages[cut_index:]
