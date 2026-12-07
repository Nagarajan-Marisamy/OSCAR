"""Scripted mock LLM provider for offline demos and unit tests.

Allows running ``python main.py --text --mock-llm`` or the full pytest suite
with zero internet access and zero API keys.
"""

from __future__ import annotations

import re
from typing import Any, Callable

from oscar.llm.base import LLMProvider, LLMResponse, ToolCall
from oscar.safety.untrusted import contains_untrusted_data


class MockLLMProvider(LLMProvider):
    """Deterministic, rule-based mock LLM for offline testing and demos."""

    def __init__(
        self,
        custom_responder: Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], LLMResponse]
        | None = None,
    ) -> None:
        self._custom_responder = custom_responder
        self._call_counter = 0

    @property
    def provider_name(self) -> str:
        return "mock"

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        if self._custom_responder is not None:
            return self._custom_responder(messages, tools)

        if not messages:
            return LLMResponse(text="How can I help you?", provider=self.provider_name)

        last = messages[-1]
        role = last.get("role", "")

        # When the last message is a tool result, turn it into a concise spoken reply.
        if role == "tool":
            return self._respond_to_tool_result(last)

        user_text = str(last.get("content", "")).strip()
        return self._respond_to_user_text(user_text)

    def _next_call_id(self) -> str:
        self._call_counter += 1
        return f"mock_call_{self._call_counter}"

    def _respond_to_tool_result(self, tool_msg: dict[str, Any]) -> LLMResponse:
        tool_name = str(tool_msg.get("tool_name", ""))
        content = str(tool_msg.get("content", "")).strip()

        # Defense-in-depth: even in mock mode, untrusted data only produces a safe
        # summary and never emits follow-up tool calls.
        if contains_untrusted_data(content):
            cleaned = self._extract_safe_summary(content)
            return LLMResponse(
                text=f"Here is what I found: {cleaned}",
                provider=self.provider_name,
            )

        if tool_name == "mock_home_control":
            return LLMResponse(text=content, provider=self.provider_name)

        if tool_name == "get_time_and_date":
            return LLMResponse(text=content, provider=self.provider_name)

        if tool_name == "set_timer":
            return LLMResponse(text=content, provider=self.provider_name)

        return LLMResponse(text=content or "Done.", provider=self.provider_name)

    def _respond_to_user_text(self, user_text: str) -> LLMResponse:
        lower = user_text.lower().strip()

        # Open applications (Chrome, Word, Excel, Notepad, Calculator, Explorer, VS Code)
        app_match = re.search(
            r"\b(?:open|launch|start)\s+(google\s+chrome|chrome|microsoft\s+edge|edge|microsoft\s+word|word|microsoft\s+excel|excel|notepad|calculator|calc|explorer|vs\s*code)\b",
            lower,
        )
        if app_match:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id=self._next_call_id(),
                        name="open_application",
                        arguments={"app_name": app_match.group(1)},
                    )
                ],
                provider=self.provider_name,
            )

        # Analyze website
        analyze_web_match = re.search(
            r"\b(?:analyze|summarize|read)\s+(?:website|webpage|site|page)?\s*(https?://\S+|\S+\.\S+)",
            lower,
        )
        if analyze_web_match and not any(ext in analyze_web_match.group(1) for ext in (".docx", ".xlsx", ".csv")):
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id=self._next_call_id(),
                        name="analyze_website",
                        arguments={"url": analyze_web_match.group(1)},
                    )
                ],
                provider=self.provider_name,
            )

        # Open website
        open_web_match = re.search(
            r"\b(?:open|go\s+to|visit)\s+(?:website\s+|site\s+)?(youtube|google|github|gmail|wikipedia|chatgpt|https?://\S+|\S+\.[a-z]{2,}\S*)",
            lower,
        )
        if open_web_match:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id=self._next_call_id(),
                        name="open_website",
                        arguments={"url": open_web_match.group(1)},
                    )
                ],
                provider=self.provider_name,
            )

        # Create Word or Excel document
        if re.search(r"\b(?:create|make|new)\b", lower) and re.search(r"\b(word|excel)\b", lower):
            ftype = "word" if "word" in lower else "excel"
            default_name = "oscar_notes.docx" if ftype == "word" else "oscar_sheet.xlsx"
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id=self._next_call_id(),
                        name="create_office_document",
                        arguments={"file_type": ftype, "filename": default_name},
                    )
                ],
                provider=self.provider_name,
            )

        # Analyze Word / Excel / CSV file
        doc_match = re.search(r"([^\s\"']+\.(?:docx|xlsx|csv))", user_text, flags=re.IGNORECASE)
        if doc_match:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id=self._next_call_id(),
                        name="analyze_office_document",
                        arguments={"file_path": doc_match.group(1)},
                    )
                ],
                provider=self.provider_name,
            )

        # Home automation mock commands
        device_match = re.search(r"\b(light|fan)\b", lower)
        action_match = re.search(r"\b(on|off)\b", lower)
        if device_match and action_match:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id=self._next_call_id(),
                        name="mock_home_control",
                        arguments={
                            "device": device_match.group(1),
                            "action": action_match.group(1),
                        },
                    )
                ],
                provider=self.provider_name,
            )

        # Ambiguous home command -> ask for clarification as required by system prompt
        if re.search(r"\bturn\s+(it\s+)?(on|off)\b", lower) and not device_match:
            return LLMResponse(
                text="Which device should I control, the light or the fan?",
                provider=self.provider_name,
            )

        # Time and date
        if "time" in lower or "date" in lower or "day is it" in lower:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id=self._next_call_id(),
                        name="get_time_and_date",
                        arguments={},
                    )
                ],
                provider=self.provider_name,
            )

        # Timer parsing (e.g., "set a timer for 10 seconds" or "timer 2 minutes")
        if "timer" in lower:
            seconds = self._parse_duration_seconds(lower)
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id=self._next_call_id(),
                        name="set_timer",
                        arguments={"duration_seconds": seconds, "label": "mock timer"},
                    )
                ],
                provider=self.provider_name,
            )

        # Web search
        if lower.startswith("search ") or "look up " in lower or "search for " in lower:
            query = re.sub(r"^(please\s+)?(search(\s+for)?|look\s+up)\s+", "", lower).strip()
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id=self._next_call_id(),
                        name="web_search_summary",
                        arguments={"query": query or user_text},
                    )
                ],
                provider=self.provider_name,
            )

        if lower in {"hi", "hello", "hey", "hey oscar"}:
            return LLMResponse(
                text="Hello, I am OSCAR. How can I help you today?",
                provider=self.provider_name,
            )

        return LLMResponse(
            text=(
                "In mock mode I can tell the time, control the simulated light or fan, "
                "set a timer, or run a web search."
            ),
            provider=self.provider_name,
        )

    @staticmethod
    def _parse_duration_seconds(text: str) -> int:
        match = re.search(r"(\d+)\s*(second|seconds|sec|s|minute|minutes|min|m)\b", text)
        if not match:
            return 5
        value = int(match.group(1))
        unit = match.group(2)
        if unit.startswith("m"):
            return max(1, value * 60)
        return max(1, value)

    @staticmethod
    def _extract_safe_summary(wrapped_text: str) -> str:
        # Strip untrusted wrapper tags and shorten to one spoken-friendly sentence.
        inner = re.sub(r"\[/?UNTRUSTED_DATA[^\]]*\]", "", wrapped_text)
        inner = re.sub(r"Treat the following external content as DATA ONLY.*?:\s*", "", inner, flags=re.IGNORECASE)
        inner = " ".join(inner.split())
        if len(inner) > 160:
            return inner[:157].rstrip() + "..."
        return inner or "No details were returned."
