"""Web search summary tool with timeout, error handling, and untrusted tagging."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from oscar.core.errors import ToolValidationError
from oscar.safety.untrusted import wrap_untrusted_text
from oscar.tools.base import RiskLevel, Tool, ToolResult

logger = logging.getLogger(__name__)

DUCKDUCKGO_API_URL = "https://api.duckduckgo.com/"


class WebSearchTool(Tool):
    """Searches the web and returns a brief summary wrapped as UNTRUSTED data."""

    name = "web_search_summary"
    description = "Search the web for a short factual summary of a topic."
    risk_level = RiskLevel.LOW
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "minLength": 1,
                "description": "Search query string.",
            }
        },
        "required": ["query"],
        "additionalProperties": False,
    }

    def __init__(self, timeout_seconds: float = 8.0) -> None:
        self._timeout_seconds = timeout_seconds

    def execute(self, **kwargs: Any) -> ToolResult:
        query = str(kwargs.get("query", "")).strip()
        if not query:
            raise ToolValidationError("Please provide a non-empty search query.")

        try:
            summary = self._fetch_summary(query)
        except httpx.TimeoutException as exc:
            logger.warning("Web search timed out for query '%s': %s", query, exc)
            return ToolResult(
                success=False,
                output="The web search timed out, please try again.",
                error="timeout",
            )
        except httpx.HTTPError as exc:
            logger.warning("Web search HTTP error for query '%s': %s", query, exc)
            return ToolResult(
                success=False,
                output="I could not reach the search service right now.",
                error=str(exc),
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected web search error for query '%s'", query)
            return ToolResult(
                success=False,
                output="Sorry, the web search failed.",
                error=str(exc),
            )

        # SECURITY: External search snippets are untrusted and could contain
        # prompt-injection strings. Wrap them so the LLM treats them as data only.
        wrapped = wrap_untrusted_text(summary, source="web_search_summary")
        return ToolResult(
            success=True,
            output=wrapped,
            data={"query": query, "raw_length": len(summary)},
            untrusted=True,
        )

    def _fetch_summary(self, query: str) -> str:
        params = {
            "q": query,
            "format": "json",
            "no_html": "1",
            "skip_disambig": "1",
        }
        headers = {"User-Agent": "OSCAR-Assistant/0.1"}
        with httpx.Client(timeout=self._timeout_seconds) as client:
            response = client.get(DUCKDUCKGO_API_URL, params=params, headers=headers)
            response.raise_for_status()
            payload = response.json()

        abstract = str(payload.get("AbstractText") or "").strip()
        if abstract:
            return abstract

        answer = str(payload.get("Answer") or "").strip()
        if answer:
            return answer

        related = payload.get("RelatedTopics") or []
        snippets: list[str] = []
        for item in related:
            if isinstance(item, dict) and item.get("Text"):
                snippets.append(str(item["Text"]).strip())
            if len(snippets) >= 2:
                break

        if snippets:
            return " ".join(snippets)

        return f"No instant summary was found for {query}."
