"""Automatic online/offline LLM switcher.

Routes requests to the primary online provider (Gemini) when internet and an
API key are available, and seamlessly switches to ``MockLLMProvider`` when
offline or when network/quota errors occur.
"""

from __future__ import annotations

import logging
import socket
from typing import Any, Callable

from oscar.core.errors import LLMError, LLMNetworkError, LLMRateLimitError
from oscar.llm.base import LLMProvider, LLMResponse

logger = logging.getLogger(__name__)


def check_internet_available(
    host: str = "generativelanguage.googleapis.com",
    port: int = 443,
    timeout_seconds: float = 0.8,
) -> bool:
    """Fast TCP reachability probe to detect whether Gemini is reachable."""
    try:
        with socket.create_connection((host, port), timeout=timeout_seconds):
            return True
    except OSError:
        return False


class AutoLLMProvider(LLMProvider):
    """Switches automatically between an online LLM and an offline fallback."""

    def __init__(
        self,
        primary: LLMProvider | None,
        fallback: LLMProvider,
        connectivity_check: Callable[[], bool] = check_internet_available,
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._connectivity_check = connectivity_check
        self._is_online = primary is not None and self._connectivity_check()

    @property
    def is_online(self) -> bool:
        """Return whether the last check/turn used the online provider."""
        return self._is_online

    @property
    def provider_name(self) -> str:
        if self._is_online and self._primary is not None:
            return self._primary.provider_name
        return self._fallback.provider_name

    def refresh_connectivity(self) -> bool:
        """Probe connectivity so UI status badges stay up to date."""
        if self._primary is None:
            self._is_online = False
            return False
        self._is_online = bool(self._connectivity_check())
        return self._is_online

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        if self._primary is None or not self.refresh_connectivity():
            self._is_online = False
            logger.info("Internet/API unavailable; handling turn in offline mode.")
            return self._fallback.chat(messages, tools=tools)

        try:
            response = self._primary.chat(messages, tools=tools)
            self._is_online = True
            return response
        except (LLMNetworkError, LLMRateLimitError, LLMError) as exc:
            logger.warning(
                "Online LLM failed (%s); falling back to offline mode for this turn.",
                exc,
            )
            self._is_online = False
            return self._fallback.chat(messages, tools=tools)
