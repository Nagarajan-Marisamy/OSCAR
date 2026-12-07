"""MOCK home automation tool for simulated light and fan control.

MOCK MODULE NOTICE:
Hardware (ESP32 + MQTT broker) is not connected in this milestone.
This module simulates smart-home devices in memory and logs the exact MQTT
topic and JSON payload a real microcontroller would receive, so it can later
be swapped for an ``paho-mqtt`` client without changing the agent or safety layer.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from oscar.core.errors import ToolValidationError
from oscar.tools.base import RiskLevel, Tool, ToolResult

logger = logging.getLogger(__name__)

SUPPORTED_DEVICES = ("light", "fan")
SUPPORTED_ACTIONS = ("on", "off")


class MockHomeTool(Tool):
    """MOCK smart-home controller keeping simulated device state in memory."""

    name = "mock_home_control"
    description = (
        "MOCK: Turn a simulated home device ('light' or 'fan') 'on' or 'off'. "
        "Logs the simulated MQTT message without controlling real hardware."
    )
    risk_level = RiskLevel.MEDIUM
    parameters = {
        "type": "object",
        "properties": {
            "device": {
                "type": "string",
                "enum": list(SUPPORTED_DEVICES),
                "description": "Target simulated device: 'light' or 'fan'.",
            },
            "action": {
                "type": "string",
                "enum": list(SUPPORTED_ACTIONS),
                "description": "Desired state: 'on' or 'off'.",
            },
        },
        "required": ["device", "action"],
        "additionalProperties": False,
    }

    def __init__(self) -> None:
        # In-memory state dictionary simulating physical GPIO/relay states.
        self._state: dict[str, str] = {device: "off" for device in SUPPORTED_DEVICES}

    def get_state(self) -> dict[str, str]:
        """Return a copy of the current simulated device state."""
        return dict(self._state)

    def execute(self, **kwargs: Any) -> ToolResult:
        device = str(kwargs.get("device", "")).strip().lower()
        action = str(kwargs.get("action", "")).strip().lower()

        if device not in SUPPORTED_DEVICES:
            allowed = ", ".join(SUPPORTED_DEVICES)
            raise ToolValidationError(
                f"Unknown device '{device}'. I only support {allowed}."
            )

        if action not in SUPPORTED_ACTIONS:
            allowed = ", ".join(SUPPORTED_ACTIONS)
            raise ToolValidationError(
                f"Unknown action '{action}'. Please say {allowed}."
            )

        # MOCK: Build the exact MQTT topic & JSON payload an ESP32 subscriber would expect.
        mqtt_topic = f"oscar/home/{device}/set"
        mqtt_payload = json.dumps(
            {"device": device, "state": action, "simulated": True}
        )

        self._state[device] = action
        logger.info("[MOCK MQTT] topic=%s payload=%s", mqtt_topic, mqtt_payload)

        spoken = f"Okay, {device} {action} (simulated)."
        return ToolResult(
            success=True,
            output=spoken,
            data={
                "mock": True,
                "device": device,
                "action": action,
                "mqtt_topic": mqtt_topic,
                "mqtt_payload": mqtt_payload,
                "state": self.get_state(),
            },
            direct_reply=True,
        )
