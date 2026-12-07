"""Ollama local LLM provider stub (not implemented yet).

How to implement later:
1. Install and run Ollama locally (e.g., ``ollama pull llama3.2:3b``) and add
   ``ollama`` or ``httpx`` calls to ``http://localhost:11434/api/chat``.
2. Keep CPU & 8 GB RAM limits in mind (prefer 1B-3B quantized models such as Q4_K_M).
3. Send ``messages`` and ``tools`` in Ollama's chat JSON format and map the returned
   message content or tool calls to ``LLMResponse``.
4. Register ``"ollama"`` in ``oscar/config/settings.py`` and ``main.py``.
"""

from __future__ import annotations

from typing import Any

from oscar.llm.base import LLMProvider, LLMResponse


class OllamaLLMProvider(LLMProvider):
    """Placeholder provider for fully offline local models via Ollama."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2:3b",
    ) -> None:
        self._base_url = base_url
        self._model = model

    @property
    def provider_name(self) -> str:
        return "ollama"

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        raise NotImplementedError(
            "OllamaLLMProvider is a stub and is not implemented yet. "
            "See the module docstring in oscar/llm/ollama_stub.py for implementation steps."
        )
