"""Safe allowlisted desktop application launcher tool (Chrome, Word, Excel, etc.)."""

from __future__ import annotations

import logging
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

from oscar.core.errors import ToolValidationError
from oscar.tools.base import RiskLevel, Tool, ToolResult

logger = logging.getLogger(__name__)

_APP_ALIASES: dict[str, str] = {
    "google chrome": "chrome",
    "browser": "chrome",
    "microsoft edge": "edge",
    "ms edge": "edge",
    "microsoft word": "word",
    "ms word": "word",
    "microsoft excel": "excel",
    "ms excel": "excel",
    "calc": "calculator",
    "files": "explorer",
    "file explorer": "explorer",
    "vs code": "vscode",
    "visual studio code": "vscode",
}

_WINDOWS_CANDIDATES: dict[str, list[str]] = {
    "chrome": [
        "chrome",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ],
    "edge": [
        "msedge",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ],
    "word": [
        "winword",
        r"C:\Program Files\Microsoft Office\root\Office16\WINWORD.EXE",
        r"C:\Program Files (x86)\Microsoft Office\root\Office16\WINWORD.EXE",
        r"C:\Program Files\Microsoft Office\Office16\WINWORD.EXE",
    ],
    "excel": [
        "excel",
        r"C:\Program Files\Microsoft Office\root\Office16\EXCEL.EXE",
        r"C:\Program Files (x86)\Microsoft Office\root\Office16\EXCEL.EXE",
        r"C:\Program Files\Microsoft Office\Office16\EXCEL.EXE",
    ],
    "notepad": ["notepad"],
    "calculator": ["calc"],
    "explorer": ["explorer"],
    "vscode": [
        "code",
        str(Path.home() / r"AppData\Local\Programs\Microsoft VS Code\Code.exe"),
    ],
}

_LINUX_CANDIDATES: dict[str, list[str]] = {
    "chrome": ["google-chrome", "chromium", "chromium-browser"],
    "edge": ["microsoft-edge"],
    "word": ["libreoffice", "lowriter"],
    "excel": ["libreoffice", "localc"],
    "notepad": ["gedit", "kate", "mousepad", "xed"],
    "calculator": ["gnome-calculator", "kcalc", "galculator"],
    "explorer": ["xdg-open", "nautilus", "dolphin", "thunar"],
    "vscode": ["code"],
}

SUPPORTED_APPS = tuple(_WINDOWS_CANDIDATES.keys())


def resolve_application_executable(app_name: str) -> list[str] | None:
    """Resolve an allowlisted application name to a safe executable command list."""
    system = platform.system().lower()
    table = _WINDOWS_CANDIDATES if system == "windows" else _LINUX_CANDIDATES
    candidates = table.get(app_name, [])

    for candidate in candidates:
        which_path = shutil.which(candidate)
        if which_path:
            if system != "windows" and candidate == "libreoffice":
                flag = "--writer" if app_name == "word" else "--calc" if app_name == "excel" else None
                return [which_path, flag] if flag else [which_path]
            return [which_path]
        if Path(candidate).exists():
            return [candidate]
    return None


class OpenApplicationTool(Tool):
    """Launches allowlisted desktop applications safely without shell execution."""

    name = "open_application"
    description = (
        "Open an installed desktop application such as chrome, edge, word, excel, "
        "notepad, calculator, explorer, or vscode, optionally with a file path."
    )
    risk_level = RiskLevel.MEDIUM
    parameters = {
        "type": "object",
        "properties": {
            "app_name": {
                "type": "string",
                "description": "Application to open (e.g., chrome, word, excel, notepad, calculator, vscode).",
            },
            "file_path": {
                "type": "string",
                "description": "Optional path to a document or spreadsheet to open in the app.",
            },
        },
        "required": ["app_name"],
        "additionalProperties": False,
    }

    def execute(self, **kwargs: Any) -> ToolResult:
        raw_name = str(kwargs.get("app_name", "")).strip().lower()
        normalized = _APP_ALIASES.get(raw_name, raw_name)
        if normalized not in SUPPORTED_APPS:
            raise ToolValidationError(
                f"Unsupported application '{raw_name}'. I can open: {', '.join(SUPPORTED_APPS)}."
            )

        cmd = resolve_application_executable(normalized)
        if cmd is None:
            return ToolResult(
                success=False,
                output=f"I could not find {normalized} installed on this computer.",
                error="app_not_found",
            )

        file_path_raw = str(kwargs.get("file_path") or "").strip()
        if file_path_raw:
            target = Path(file_path_raw).expanduser()
            if not target.exists():
                raise ToolValidationError(f"File not found: {file_path_raw}")
            cmd = [*cmd, str(target.resolve())]

        try:
            # Never pass shell=True; invoke resolved binary directly.
            kwargs_popen: dict[str, Any] = {
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
            }
            if os.name == "nt":
                kwargs_popen["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
            subprocess.Popen(cmd, **kwargs_popen)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to launch application '%s'", normalized)
            return ToolResult(
                success=False,
                output=f"I could not start {normalized}.",
                error=str(exc),
            )

        spoken = f"Opening {normalized}." if not file_path_raw else f"Opening {Path(file_path_raw).name} in {normalized}."
        return ToolResult(
            success=True,
            output=spoken,
            data={"app_name": normalized, "command": cmd},
            direct_reply=True,
        )
