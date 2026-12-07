"""Groq LLM provider stub (not implemented yet).

How to implement later:
1. Add ``groq`` to ``requirements.txt`` and ``GROQ_API_KEY=`` to ``.env`` / ``OscarSettings``.
2. Initialize ``groq.Groq(api_key=...)`` in ``__init__``.
3. Convert OSCAR's ``messages`` and ``tools`` JSON schemas into OpenAI-compatible
   chat-completion payloads and parse ``tool_calls`` or ``message.content`` into
   ``LLMResponse``.
4. Register ``"groq"`` in ``oscar/config/settings.py`` and ``main.py``.
"""

from __future__ import annotations

from typing import Any

from oscar.llm.base import LLMProvider, LLMResponse


class GroqLLMProvider(LLMProvider):
    """Placeholder provider for Groq Cloud inference (Llama / Mixtral models)."""

    def __init__(self, api_key: str = "", model: str = "llama-3.1-8b-instant") -> None:
        self._api_key = api_key
        self._model = model

    @property
    def provider_name(self) -> str:
        return "groq"

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        raise NotImplementedError(
            "GroqLLMProvider is a stub and is not implemented yet. "
            "See the module docstring in oscar/llm/groq_stub.py for implementation steps."
        )
