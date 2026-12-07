"""Tool registry with automatic module discovery and JSON-schema validation."""

from __future__ import annotations

import importlib
import inspect
import logging
import pkgutil
from pathlib import Path
from typing import Any

import jsonschema
from jsonschema import ValidationError as JsonSchemaValidationError

from oscar.core.errors import ToolError, ToolValidationError
from oscar.tools.base import Tool, ToolResult

logger = logging.getLogger(__name__)

_SKIP_MODULES = {"__init__", "base", "registry"}


class ToolRegistry:
    """Discovers, stores, validates, and executes ``Tool`` subclasses."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """Register a tool instance by its unique ``name``."""
        if not getattr(tool, "name", None):
            raise ToolError(f"Tool class {type(tool).__name__} must define a non-empty name.")
        if tool.name in self._tools:
            logger.warning("Overwriting already registered tool '%s'.", tool.name)
        self._tools[tool.name] = tool
        logger.debug("Registered tool '%s' (risk=%s).", tool.name, tool.risk_level.value)

    def get(self, name: str) -> Tool | None:
        """Look up a registered tool by name."""
        return self._tools.get(name)

    def list_tools(self) -> list[Tool]:
        """Return all registered tools sorted by name."""
        return [self._tools[k] for k in sorted(self._tools)]

    def list_schemas(self) -> list[dict[str, Any]]:
        """Return JSON-schema definitions for all registered tools."""
        return [tool.to_llm_schema() for tool in self.list_tools()]

    def validate_arguments(self, tool_name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
        """Validate ``arguments`` against the tool's JSON schema.

        Raises:
            ToolError: If the tool does not exist.
            ToolValidationError: If arguments fail schema validation.
        """
        tool = self.get(tool_name)
        if tool is None:
            raise ToolError(f"Unknown tool: {tool_name}")

        args = arguments if arguments is not None else {}
        if not isinstance(args, dict):
            raise ToolValidationError(
                f"Arguments for {tool_name} must be a JSON object."
            )

        schema = getattr(tool, "parameters", None) or {"type": "object", "properties": {}}
        try:
            jsonschema.validate(instance=args, schema=schema)
        except JsonSchemaValidationError as exc:
            # Build a concise, spoken-friendly validation error message.
            path = ".".join(str(p) for p in exc.path) if exc.path else ""
            detail = f"Invalid {path}: {exc.message}" if path else exc.message
            raise ToolValidationError(
                f"Invalid arguments for {tool_name}. {detail}"
            ) from exc

        return args

    def execute(self, tool_name: str, arguments: dict[str, Any] | None = None) -> ToolResult:
        """Validate arguments and execute the named tool."""
        tool = self.get(tool_name)
        if tool is None:
            raise ToolError(f"Unknown tool: {tool_name}")

        validated = self.validate_arguments(tool_name, arguments)
        return tool.execute(**validated)

    def discover(self, package_path: str = "oscar.tools") -> list[str]:
        """Auto-discover and register every concrete ``Tool`` subclass in ``oscar/tools/``.

        Returns:
            List of newly discovered tool names.
        """
        package = importlib.import_module(package_path)
        search_paths = [str(Path(package.__file__).parent)] if package.__file__ else list(package.__path__)

        discovered: list[str] = []
        for module_info in pkgutil.iter_modules(search_paths):
            if module_info.name in _SKIP_MODULES or module_info.name.startswith("_"):
                continue

            full_module_name = f"{package_path}.{module_info.name}"
            module = importlib.import_module(full_module_name)

            for _, obj in inspect.getmembers(module, inspect.isclass):
                if (
                    issubclass(obj, Tool)
                    and obj is not Tool
                    and not inspect.isabstract(obj)
                    and obj.__module__ == module.__name__
                ):
                    instance = obj()
                    self.register(instance)
                    discovered.append(instance.name)

        return sorted(discovered)
