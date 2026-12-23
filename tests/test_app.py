"""Headless AppTest suite for demo/app.py (Streamlit 1.69)."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "demo" / "app.py"


def test_demo_app_offline_load_and_disclaimer() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=25).run()
    assert not at.exception
    assert at.warning
    assert "not legal" in at.warning[0].value.lower()
    assert len(at.metric) == 4


def test_demo_app_switch_detector_and_synthetic_mode() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception
    at.segmented_control(key="detector_choice").set_value("NoiseNet_Aug").run()
    assert not at.exception
    at.segmented_control(key="source_mode").set_value("Generate synthetic sample").run()
    assert not at.exception
    assert len(at.metric) == 4


def test_demo_app_imports_repo_root_without_pythonpath(monkeypatch) -> None:
    import sys

    repo_str = str(APP_PATH.parent.parent)
    filtered = [p for p in sys.path if p not in ("", repo_str)]
    monkeypatch.setattr(sys, "path", filtered)
    at = AppTest.from_file(str(APP_PATH), default_timeout=25).run()
    assert not at.exception
    assert repo_str in sys.path
