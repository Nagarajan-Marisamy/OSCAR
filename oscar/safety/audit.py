"""Append-only JSON-lines audit logger for all tool decisions and executions."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SENSITIVE_KEY_MARKERS = ("api_key", "apikey", "secret", "token", "password", "authorization")


class AuditLogger:
    """Thread-safe append-only JSONL writer for OSCAR safety and tool audits."""

    def __init__(
        self,
        log_path: Path | str = "logs/audit.jsonl",
        secrets_to_redact: list[str] | None = None,
    ) -> None:
        self._path = Path(log_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._secrets = [s for s in (secrets_to_redact or []) if s]

    @property
    def log_path(self) -> Path:
        """Return the path to the JSON-lines audit log file."""
        return self._path

    def record(
        self,
        *,
        transcript: str,
        chosen_tool: str,
        arguments: dict[str, Any],
        risk_level: str,
        confirmation_needed: bool,
        confirmation_answer: str | None,
        result: dict[str, Any],
        llm_provider: str,
    ) -> dict[str, Any]:
        """Append a single audit entry as one JSON line and flush immediately."""
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "transcript": self._redact_text(transcript),
            "chosen_tool": chosen_tool,
            "arguments": self._sanitize_value(arguments),
            "risk_level": risk_level,
            "confirmation_needed": confirmation_needed,
            "confirmation_answer": confirmation_answer,
            "result": self._sanitize_value(result),
            "llm_provider": llm_provider,
        }

        line = json.dumps(entry, ensure_ascii=False)
        with self._lock:
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()

        return entry

    def _redact_text(self, value: str) -> str:
        redacted = value
        for secret in self._secrets:
            if secret in redacted:
                redacted = redacted.replace(secret, "[REDACTED]")
        return redacted

    def _sanitize_value(self, value: Any) -> Any:
        if isinstance(value, dict):
            sanitized: dict[str, Any] = {}
            for k, v in value.items():
                key_lower = str(k).lower()
                if any(marker in key_lower for marker in _SENSITIVE_KEY_MARKERS):
                    sanitized[k] = "[REDACTED]"
                else:
                    sanitized[k] = self._sanitize_value(v)
            return sanitized
        if isinstance(value, list):
            return [self._sanitize_value(item) for item in value]
        if isinstance(value, str):
            return self._redact_text(value)
        return value
