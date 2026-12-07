"""Tests for configuration loading and secret redaction in logs."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from oscar.config.settings import SecretRedactingFilter, load_settings
from oscar.core.errors import ConfigError


def test_load_default_settings_without_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    settings = load_settings(env_file=None)
    assert settings.llm.provider == "gemini"
    assert settings.voice.stt_model_size == "base"
    assert settings.voice.stt_compute_type == "int8"
    assert settings.voice.language == "auto"
    assert settings.agent.max_tool_calls_per_request == 3
    assert settings.safety.allow_high_risk is False
    assert settings.get_gemini_api_key() == ""


def test_load_settings_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_settings(config_path=tmp_path / "missing.yaml", env_file=None)


def test_secret_redacting_filter_masks_api_key() -> None:
    fake_secret = "FAKE_SECRET_KEY_12345"
    flt = SecretRedactingFilter([fake_secret])
    record = logging.LogRecord(
        name="oscar.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Failed request with key %s and GEMINI_API_KEY=other_secret",
        args=(fake_secret,),
        exc_info=None,
    )
    assert flt.filter(record) is True
    rendered = record.getMessage()
    assert fake_secret not in rendered
    assert "other_secret" not in rendered
    assert "[REDACTED]" in rendered
