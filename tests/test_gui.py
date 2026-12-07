"""Tests for the Jarvis-style HUD GUI, confirmation bridge, and --gui CLI flag."""

from __future__ import annotations

import threading
import tkinter as tk
from pathlib import Path

import pytest

from main import build_agent, parse_args
from oscar.config.settings import load_settings
from oscar.gui.jarvis_hud import ConfirmationBridge, JarvisHUD


def test_cli_parses_gui_flag() -> None:
    args = parse_args(["--gui", "--mock-llm", "--speak"])
    assert args.gui is True
    assert args.mock_llm is True
    assert args.speak is True


def test_confirmation_bridge_accepts_answer_and_times_out() -> None:
    bridge = ConfirmationBridge()
    bridge.begin_wait()
    assert bridge.is_pending is True

    def answer_soon() -> None:
        bridge.submit_answer("yes")

    threading.Timer(0.05, answer_soon).start()
    assert bridge.wait_for_answer(1.0) == "yes"
    assert bridge.is_pending is False

    bridge.begin_wait()
    with pytest.raises(TimeoutError):
        bridge.wait_for_answer(0.05)
    assert bridge.is_pending is False


def test_jarvis_hud_initializes_and_runs_turn(tmp_path: Path) -> None:
    settings = load_settings(env_file=None)
    settings.safety.audit_log_path = str(tmp_path / "audit.jsonl")

    try:
        hud = JarvisHUD(
            settings=settings,
            agent_factory=lambda p, l, t: build_agent(
                settings=settings,
                prompt_fn=p,
                listen_fn=l,
                on_timer_complete=t,
                force_mock_llm=True,
            ),
            force_mock_llm=True,
            speak_replies=False,
        )
    except tk.TclError:
        pytest.skip("No graphical display available for Tkinter smoke test.")

    try:
        hud._root.update_idletasks()
        result = hud._agent.handle_input("what time is it")
        assert "It is " in result.reply
    finally:
        hud._on_close()
