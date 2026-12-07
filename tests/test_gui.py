"""Tests for the modern Jarvis HUD controller, live SSE events, and confirmation bridge."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from main import build_agent, parse_args
from oscar.config.settings import load_settings
from oscar.gui.jarvis_hud import HUD_HTML_PATH, ConfirmationBridge, JarvisHUD


def test_cli_parses_gui_flag() -> None:
    args = parse_args(["--gui", "--mock-llm", "--no-speak"])
    assert args.gui is True
    assert args.mock_llm is True
    assert args.no_speak is True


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


def test_hud_html_asset_present() -> None:
    html = HUD_HTML_PATH.read_text(encoding="utf-8")
    assert "O.S.C.A.R." in html
    assert "JARVIS" not in html.upper()
    assert "J.A.R.V.I.S" not in html.upper()
    assert "reactorCanvas" in html
    assert "EventSource(\"/events\")" in html


def test_jarvis_hud_end_to_end_confirmation_and_live_partial_events(tmp_path: Path) -> None:
    settings = load_settings(env_file=None)
    settings.safety.audit_log_path = str(tmp_path / "audit.jsonl")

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
        enable_hands_free=False,
        open_browser=False,
    )

    events_queue = hud._broker.subscribe()
    try:
        snap = hud.get_snapshot()
        assert snap["mode_label"] == "OFFLINE // MOCK MODE"

        # Test partial STT streaming event while user speaks
        fake_stt = SimpleNamespace(transcribe=lambda _a, _sr: "turn on the")
        hud._spawn_partial_stt(fake_stt, np.ones(1600, dtype=np.float32), 16000)

        # Trigger MEDIUM tool requiring confirmation
        hud.handle_text_command("turn on the light")

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if hud.get_snapshot()["pending_confirm"]:
                break
            time.sleep(0.05)
        assert hud.get_snapshot()["pending_confirm"] == "Turn on the light, yes or no?"

        # Confirm via text/button route
        hud.handle_text_command("yes")

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if hud.get_snapshot()["home_state"].get("light") == "on":
                break
            time.sleep(0.05)
        assert hud.get_snapshot()["home_state"].get("light") == "on"

        # Verify SSE events were published (including partial words and latency)
        collected: list[dict] = []
        while not events_queue.empty():
            raw_line = events_queue.get_nowait()
            if raw_line.startswith("data: "):
                collected.append(json.loads(raw_line[6:]))

        event_types = {ev["type"] for ev in collected}
        assert "confirm_show" in event_types
        assert "home" in event_types
        assert "audit" in event_types
        assert "latency" in event_types
        assert any(ev.get("type") == "partial" and ev.get("text") == "turn on the" for ev in collected)
    finally:
        hud._broker.unsubscribe(events_queue)
        hud.stop()
