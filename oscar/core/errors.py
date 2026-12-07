"""Custom exception hierarchy for OSCAR.

Keeping domain-specific exceptions separate makes it easy for the agent loop
to catch failures cleanly and turn them into short spoken messages.
"""


class OscarError(Exception):
    """Base class for all OSCAR application exceptions."""


class ConfigError(OscarError):
    """Raised when configuration or required environment settings are invalid."""


class LLMError(OscarError):
    """Base class for LLM provider failures."""


class LLMRateLimitError(LLMError):
    """Raised when the LLM provider returns HTTP 429 or quota exhaustion."""


class LLMNetworkError(LLMError):
    """Raised on transient network or timeout errors communicating with the LLM."""


class ToolError(OscarError):
    """Base class for tool discovery and execution errors."""


class ToolValidationError(ToolError):
    """Raised when tool arguments fail JSON-schema or domain validation."""


class SafetyError(OscarError):
    """Base class for safety, permission, and confirmation errors."""


class PermissionDeniedError(SafetyError):
    """Raised when a tool call is blocked by safety policy."""


class VoiceError(OscarError):
    """Base class for voice pipeline errors (wake word, STT, TTS)."""


class AudioIOError(VoiceError):
    """Raised when microphone recording or speaker playback fails."""
