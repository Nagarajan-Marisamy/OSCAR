"""Google Gemini LLM provider using the official ``google-genai`` SDK.

Supports tool/function calling, configurable model selection via ``config.yaml``,
API key loading from ``.env``, and single-retry resilience on rate limits (429)
or transient network failures.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from oscar.core.errors import ConfigError, LLMError, LLMNetworkError, LLMRateLimitError
from oscar.llm.base import OSCAR_SYSTEM_PROMPT, LLMProvider, LLMResponse, ToolCall

logger = logging.getLogger(__name__)


class GeminiLLMProvider(LLMProvider):
    """Default LLM provider powered by the Google GenAI Python SDK."""

    def __init__(
        self,
        api_key: str,
        model: str,
        temperature: float = 0.3,
        max_output_tokens: int = 150,
        request_timeout_seconds: float = 15.0,
        retry_delay_seconds: float = 1.5,
        client: Any | None = None,
    ) -> None:
        if not api_key and client is None:
            raise ConfigError(
                "GEMINI_API_KEY is missing. Add it to .env or run with --mock-llm."
            )

        self._model = model
        self._temperature = temperature
        self._max_output_tokens = max_output_tokens
        self._request_timeout_seconds = request_timeout_seconds
        self._retry_delay_seconds = retry_delay_seconds
        self._client = client

        if self._client is None:
            try:
                from google import genai
                from google.genai import types
            except ImportError as exc:
                raise ConfigError(
                    "google-genai package is not installed. Run pip install -r requirements.txt."
                ) from exc

            # Timeout is configured in milliseconds on HttpOptions in google-genai.
            timeout_ms = int(self._request_timeout_seconds * 1000)
            self._client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=timeout_ms),
            )

    @property
    def provider_name(self) -> str:
        return "gemini"

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """Send messages and tool declarations to Gemini with 1 retry on 429/network error."""
        from google.genai import types

        system_instruction, contents = self._build_contents(messages, types)
        gemini_tools = self._build_tools(tools, types)

        # Disable hidden thinking tokens when supported for snappy voice latency.
        thinking_cfg = None
        if hasattr(types, "ThinkingConfig"):
            thinking_cfg = types.ThinkingConfig(thinking_budget=0)

        config = types.GenerateContentConfig(
            system_instruction=system_instruction or OSCAR_SYSTEM_PROMPT,
            temperature=self._temperature,
            max_output_tokens=self._max_output_tokens,
            tools=gemini_tools or None,
            thinking_config=thinking_cfg,
        )

        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                response = self._client.models.generate_content(
                    model=self._model,
                    contents=contents,
                    config=config,
                )
                return self._parse_response(response)
            except Exception as exc:  # noqa: BLE001 - SDK raises varied transport/API errors
                last_exc = exc
                error_kind = self._classify_error(exc)
                if error_kind in {"rate_limit", "network"} and attempt == 0:
                    logger.warning(
                        "Gemini transient %s error; retrying once after %.1fs.",
                        error_kind,
                        self._retry_delay_seconds,
                    )
                    time.sleep(self._retry_delay_seconds)
                    continue

                if error_kind == "rate_limit":
                    raise LLMRateLimitError("Gemini rate limit (429) exceeded.") from exc
                if error_kind == "network":
                    raise LLMNetworkError(f"Gemini network error: {type(exc).__name__}") from exc
                raise LLMError(f"Gemini API failure: {type(exc).__name__}") from exc

        raise LLMError(f"Gemini request failed: {type(last_exc).__name__}")

    @staticmethod
    def _classify_error(exc: Exception) -> str:
        text = str(exc).lower()
        name = type(exc).__name__.lower()
        status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)

        if status_code == 429 or "429" in text or "resource_exhausted" in text or "rate limit" in text:
            return "rate_limit"

        network_markers = (
            "timeout",
            "timed out",
            "connection",
            "connecterror",
            "network",
            "unreachable",
            "temporary failure",
            "503",
            "502",
        )
        if any(marker in text or marker in name for marker in network_markers):
            return "network"

        return "other"

    @classmethod
    def _clean_schema_for_gemini(cls, schema: dict[str, Any] | None) -> dict[str, Any] | None:
        """Strip JSON-Schema keywords unsupported by Gemini's FunctionDeclaration."""
        if not schema:
            return None
        cleaned: dict[str, Any] = {}
        for key, value in schema.items():
            if key in {"additionalProperties", "$schema"}:
                continue
            if isinstance(value, dict):
                if key == "properties":
                    cleaned[key] = {
                        prop_name: cls._clean_schema_for_gemini(prop_schema)
                        for prop_name, prop_schema in value.items()
                    }
                else:
                    cleaned[key] = cls._clean_schema_for_gemini(value)
            elif isinstance(value, list):
                cleaned[key] = [
                    cls._clean_schema_for_gemini(item) if isinstance(item, dict) else item
                    for item in value
                ]
            else:
                cleaned[key] = value
        return cleaned

    @classmethod
    def _build_tools(
        cls,
        tools: list[dict[str, Any]] | None,
        types_mod: Any,
    ) -> list[Any]:
        if not tools:
            return []
        declarations = []
        for tool in tools:
            cleaned_params = cls._clean_schema_for_gemini(tool.get("parameters"))
            declarations.append(
                types_mod.FunctionDeclaration(
                    name=tool["name"],
                    description=tool.get("description", ""),
                    parameters=cleaned_params,
                )
            )
        return [types_mod.Tool(function_declarations=declarations)]

    @staticmethod
    def _build_contents(
        messages: list[dict[str, Any]],
        types_mod: Any,
    ) -> tuple[str, list[Any]]:
        system_parts: list[str] = []
        contents: list[Any] = []

        for msg in messages:
            role = msg.get("role", "user")
            if role == "system":
                text = str(msg.get("content", "")).strip()
                if text:
                    system_parts.append(text)
                continue

            if role == "user":
                contents.append(
                    types_mod.Content(
                        role="user",
                        parts=[types_mod.Part.from_text(text=str(msg.get("content", "")))],
                    )
                )
            elif role == "assistant":
                parts: list[Any] = []
                text = msg.get("content")
                if text:
                    parts.append(types_mod.Part.from_text(text=str(text)))
                for tc in msg.get("tool_calls", []) or []:
                    sig = tc.get("thought_signature")
                    if sig is not None:
                        parts.append(
                            types_mod.Part(
                                function_call=types_mod.FunctionCall(
                                    name=tc["name"],
                                    args=tc.get("arguments", {}),
                                ),
                                thought_signature=sig,
                            )
                        )
                    else:
                        parts.append(
                            types_mod.Part.from_function_call(
                                name=tc["name"],
                                args=tc.get("arguments", {}),
                            )
                        )
                if parts:
                    contents.append(types_mod.Content(role="model", parts=parts))
            elif role == "tool":
                tool_name = str(msg.get("tool_name", "unknown_tool"))
                result_text = str(msg.get("content", ""))
                contents.append(
                    types_mod.Content(
                        role="user",
                        parts=[
                            types_mod.Part.from_function_response(
                                name=tool_name,
                                response={"result": result_text},
                            )
                        ],
                    )
                )

        return "\n".join(system_parts), contents

    def _parse_response(self, response: Any) -> LLMResponse:
        tool_calls: list[ToolCall] = []

        # Prefer reading candidate parts so we capture any Gemini 3.x thought_signature.
        candidates = getattr(response, "candidates", None) or []
        if candidates:
            content = getattr(candidates[0], "content", None)
            parts = getattr(content, "parts", None) or []
            for idx, part in enumerate(parts, start=1):
                fc = getattr(part, "function_call", None)
                if fc is None:
                    continue
                name = getattr(fc, "name", "")
                args = getattr(fc, "args", None) or {}
                if not isinstance(args, dict):
                    args = dict(args)
                sig = getattr(part, "thought_signature", None)
                tool_calls.append(
                    ToolCall(
                        id=f"gemini_call_{idx}",
                        name=name,
                        arguments=args,
                        thought_signature=sig,
                    )
                )

        if not tool_calls:
            function_calls = getattr(response, "function_calls", None) or []
            for idx, fc in enumerate(function_calls, start=1):
                name = getattr(fc, "name", "")
                args = getattr(fc, "args", None) or {}
                if not isinstance(args, dict):
                    args = dict(args)
                tool_calls.append(
                    ToolCall(id=f"gemini_call_{idx}", name=name, arguments=args)
                )

        text: str | None = None
        if not tool_calls:
            raw_text = getattr(response, "text", None)
            if isinstance(raw_text, str) and raw_text.strip():
                text = raw_text.strip()

        return LLMResponse(
            text=text,
            tool_calls=tool_calls,
            provider=self.provider_name,
            raw=response,
        )
