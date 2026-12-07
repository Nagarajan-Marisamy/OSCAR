"""Application settings loader and secret-safe logging setup.

Uses ``pydantic-settings`` to load API keys exclusively from ``.env`` / environment
variables and merges them with structured defaults from ``config.yaml``.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from oscar.core.errors import ConfigError

DEFAULT_CONFIG_PATH = Path(__file__).with_name("config.yaml")


class LLMSettings(BaseModel):
    """Settings controlling the LLM backend."""

    provider: Literal["gemini", "mock"] = "gemini"
    auto_offline_fallback: bool = True
    # Never hard-code the model in provider code; read it from config.
    gemini_model: str = "gemini-3.5-flash-lite"
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=150, ge=16, le=4096)
    request_timeout_seconds: float = Field(default=15.0, gt=0.0)


class VoiceSettings(BaseModel):
    """Settings for wake word, STT, TTS, and microphone capture."""

    wake_word: str = "hey oscar"
    use_push_to_talk: bool = False
    wake_word_model_path: str = ""
    stt_model_size: str = "base"
    stt_compute_type: str = "int8"
    language: str = "auto"
    use_cloud_stt_when_online: bool = True
    tts_engine: Literal["piper", "pyttsx3"] = "piper"
    piper_model_path: str = "models/en_US-joe-medium.onnx"
    piper_hi_model_path: str = "models/hi_IN-pratham-medium.onnx"
    piper_ml_model_path: str = "models/ml_IN-arjun-medium.onnx"
    piper_ta_model_path: str = "models/ta_IN-google-medium.onnx"
    silence_timeout_seconds: float = Field(default=0.75, gt=0.1)
    sample_rate: int = Field(default=16000, ge=8000, le=48000)


class AgentSettings(BaseModel):
    """Settings for the core agent conversation loop."""

    max_history_turns: int = Field(default=10, ge=1, le=100)
    max_tool_calls_per_request: int = Field(default=3, ge=1, le=10)


class SafetySettings(BaseModel):
    """Settings for risk-based permissions, confirmations, and audit logs."""

    allow_high_risk: bool = False
    confirmation_timeout_seconds: float = Field(default=10.0, gt=0.5)
    audit_log_path: str = "logs/audit.jsonl"
    trusted_medium_tools: list[str] = Field(default_factory=list)


class LoggingSettings(BaseModel):
    """Settings for structured file and console logging."""

    level: str = "INFO"
    file: str = "logs/oscar.log"


class OscarSettings(BaseSettings):
    """Root settings object combining ``config.yaml`` and ``.env`` secrets."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_nested_delimiter="__",
    )

    # Read from .env only; SecretStr prevents accidental printing in repr/logs.
    gemini_api_key: SecretStr = Field(default=SecretStr(""), alias="GEMINI_API_KEY")

    llm: LLMSettings = Field(default_factory=LLMSettings)
    voice: VoiceSettings = Field(default_factory=VoiceSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    safety: SafetySettings = Field(default_factory=SafetySettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)

    def get_gemini_api_key(self) -> str:
        """Return the raw Gemini API key string, or empty string if unset."""
        return self.gemini_api_key.get_secret_value().strip()


class SecretRedactingFilter(logging.Filter):
    """Logging filter that scrubs known API keys from log records.

    This guarantees secrets cannot leak into console output or log files even
    if a third-party SDK formats request details into an exception message.
    """

    def __init__(self, secrets: list[str]) -> None:
        super().__init__()
        self._secrets = [s for s in secrets if s]
        self._key_pattern = re.compile(r"(GEMINI_API_KEY=)([^\s&\"']+)")

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        redacted = self._key_pattern.sub(r"\1[REDACTED]", message)
        for secret in self._secrets:
            if secret in redacted:
                redacted = redacted.replace(secret, "[REDACTED]")
        if redacted != message:
            record.msg = redacted
            record.args = ()
        return True


def load_settings(
    config_path: Path | str | None = None,
    env_file: Path | str | None = ".env",
) -> OscarSettings:
    """Load and validate OSCAR settings from YAML and ``.env``.

    Args:
        config_path: Optional path to a YAML config file. Defaults to
            ``oscar/config/config.yaml``.
        env_file: Optional path to ``.env``. Pass ``None`` in tests to skip
            reading a local ``.env`` file.

    Returns:
        Validated ``OscarSettings`` instance.
    """
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise ConfigError(f"Configuration file not found: {path}")

    try:
        raw_text = path.read_text(encoding="utf-8")
        yaml_data = yaml.safe_load(raw_text) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc

    if not isinstance(yaml_data, dict):
        raise ConfigError(f"Configuration root in {path} must be a mapping.")

    try:
        return OscarSettings(_env_file=env_file, **yaml_data)
    except Exception as exc:
        raise ConfigError(f"Failed to validate settings: {exc}") from exc


def configure_logging(settings: OscarSettings, console: bool = True) -> logging.Logger:
    """Configure root logging with file rotation-safe setup and secret redaction.

    Args:
        settings: Loaded ``OscarSettings`` instance.
        console: Whether to also log to stderr (useful to disable in clean text UI
            or keep at WARNING level).

    Returns:
        The ``oscar`` package logger.
    """
    log_path = Path(settings.logging.file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    level_name = settings.logging.level.upper()
    level = getattr(logging, level_name, logging.INFO)

    secret_filter = SecretRedactingFilter([settings.get_gemini_api_key()])
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    oscar_logger = logging.getLogger("oscar")
    oscar_logger.setLevel(level)
    oscar_logger.handlers.clear()
    oscar_logger.propagate = False

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    file_handler.addFilter(secret_filter)
    oscar_logger.addHandler(file_handler)

    if console:
        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(level)
        stream_handler.setFormatter(formatter)
        stream_handler.addFilter(secret_filter)
        oscar_logger.addHandler(stream_handler)

    return oscar_logger
