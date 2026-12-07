"""Website opener and safe webpage analyzer tools."""

from __future__ import annotations

import logging
import webbrowser
from typing import Any
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

from oscar.core.errors import ToolValidationError
from oscar.safety.untrusted import wrap_untrusted_text
from oscar.tools.base import RiskLevel, Tool, ToolResult

logger = logging.getLogger(__name__)

_SITE_SHORTCUTS: dict[str, str] = {
    "google": "https://www.google.com",
    "youtube": "https://www.youtube.com",
    "github": "https://github.com",
    "gmail": "https://mail.google.com",
    "wikipedia": "https://en.wikipedia.org",
    "chatgpt": "https://chatgpt.com",
    "ai studio": "https://aistudio.google.com",
    "google ai studio": "https://aistudio.google.com",
}


def normalize_http_url(raw_target: str) -> str:
    """Normalize a site name, domain, or URL and allow only http/https schemes."""
    cleaned = raw_target.strip()
    if not cleaned:
        raise ToolValidationError("Please provide a website URL or name.")

    lower = cleaned.lower()
    if lower in _SITE_SHORTCUTS:
        return _SITE_SHORTCUTS[lower]

    # Reject dangerous non-web schemes explicitly.
    if "://" in cleaned:
        parsed = urlparse(cleaned)
        if parsed.scheme.lower() not in {"http", "https"}:
            raise ToolValidationError(
                f"Blocked unsupported URL scheme '{parsed.scheme}'. Only http and https are allowed."
            )
        if not parsed.netloc:
            raise ToolValidationError(f"Invalid website URL: {cleaned}")
        return cleaned

    if " " in cleaned and "." not in cleaned:
        # Treat plain phrase without dots as a shortcut miss -> search-safe Google URL or error.
        raise ToolValidationError(
            f"'{cleaned}' does not look like a website domain (for example, wikipedia.org)."
        )

    candidate = f"https://{cleaned}"
    parsed = urlparse(candidate)
    if not parsed.netloc or "." not in parsed.netloc:
        raise ToolValidationError(f"Invalid website address: {cleaned}")
    return candidate


class OpenWebsiteTool(Tool):
    """Opens an HTTP/HTTPS website in the user's browser."""

    name = "open_website"
    description = (
        "Open a website URL or popular site name (like youtube, google, github, "
        "wikipedia, or any domain) in the web browser."
    )
    risk_level = RiskLevel.MEDIUM
    parameters = {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "minLength": 1,
                "description": "Website URL, domain (e.g. python.org), or site name (e.g. youtube).",
            }
        },
        "required": ["url"],
        "additionalProperties": False,
    }

    def execute(self, **kwargs: Any) -> ToolResult:
        url = normalize_http_url(str(kwargs.get("url", "")))
        try:
            webbrowser.open(url)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to open website '%s': %s", url, exc)
            return ToolResult(
                success=False,
                output="I could not open that website in the browser.",
                error=str(exc),
            )

        host = urlparse(url).netloc.removeprefix("www.")
        return ToolResult(
            success=True,
            output=f"Opening {host}.",
            data={"url": url},
            direct_reply=True,
        )


class AnalyzeWebsiteTool(Tool):
    """Fetches a webpage, extracts readable text, and wraps it as UNTRUSTED data."""

    name = "analyze_website"
    description = (
        "Fetch a public webpage over HTTP/HTTPS and extract its title and main text "
        "so OSCAR can analyze or summarize it."
    )
    risk_level = RiskLevel.LOW
    parameters = {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "minLength": 1,
                "description": "Website URL, domain, or site name to fetch and analyze.",
            },
            "question": {
                "type": "string",
                "description": "Optional specific question to answer about the webpage.",
            },
        },
        "required": ["url"],
        "additionalProperties": False,
    }

    def __init__(self, timeout_seconds: float = 8.0, max_chars: int = 2400) -> None:
        self._timeout_seconds = timeout_seconds
        self._max_chars = max_chars

    def execute(self, **kwargs: Any) -> ToolResult:
        url = normalize_http_url(str(kwargs.get("url", "")))
        try:
            title, body_text = self._fetch_and_extract(url)
        except httpx.TimeoutException:
            return ToolResult(
                success=False,
                output="That website took too long to respond.",
                error="timeout",
            )
        except httpx.HTTPError as exc:
            return ToolResult(
                success=False,
                output="I could not load that website.",
                error=str(exc),
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected error analyzing website '%s'", url)
            return ToolResult(
                success=False,
                output="Sorry, I could not analyze that webpage.",
                error=str(exc),
            )

        raw_summary = f"Page Title: {title}\nURL: {url}\nContent:\n{body_text}"
        # SECURITY: Webpage text is external and untrusted; wrap to block prompt injection.
        wrapped = wrap_untrusted_text(raw_summary, source="analyze_website")
        return ToolResult(
            success=True,
            output=wrapped,
            data={"url": url, "title": title, "chars": len(body_text)},
            untrusted=True,
        )

    def _fetch_and_extract(self, url: str) -> tuple[str, str]:
        headers = {"User-Agent": "OSCAR-Assistant/0.1"}
        with httpx.Client(timeout=self._timeout_seconds, follow_redirects=True) as client:
            response = client.get(url, headers=headers)
            response.raise_for_status()
            html = response.text[:250_000]

        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg", "footer", "nav"]):
            tag.decompose()

        title = (soup.title.string or "").strip() if soup.title and soup.title.string else url
        text = " ".join(soup.get_text(separator=" ").split())
        if len(text) > self._max_chars:
            text = text[: self._max_chars].rstrip() + "..."
        return title, text or "No readable text found on this page."
