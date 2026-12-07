"""Zero-console desktop launcher for OSCAR.

Double-clicking this file (via ``pythonw.exe``) or the Desktop shortcut starts
OSCAR in standalone GUI mode with automatic online/offline detection and no
command-line window.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _show_error(title: str, message: str) -> None:
    try:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(title, message)
        root.destroy()
    except Exception:
        print(f"{title}: {message}", file=sys.stderr)


def launch() -> int:
    project_root = Path(__file__).resolve().parent
    os.chdir(project_root)
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    try:
        from main import main

        return main(["--gui"])
    except Exception as exc:  # noqa: BLE001
        _show_error("OSCAR Startup Error", f"Could not launch OSCAR:\n{exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(launch())
