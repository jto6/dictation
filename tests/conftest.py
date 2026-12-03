"""Load dictate-daemon.py (hyphenated, so not importable by name) as `dd`.

Importing it has no side effects beyond module-level definitions. The autouse
fixture keeps tests from writing to the live daemon log or popping desktop
notifications.
"""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

_spec = importlib.util.spec_from_file_location("dictate_daemon", ROOT / "dictate-daemon.py")
dd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dd)


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(dd, "LOG_FILE", tmp_path / "daemon.log")
    # Never open a real SSH tunnel from a test; test_remote.py builds its own backend.
    monkeypatch.setattr(dd, "REMOTE_ENABLED", False)
    monkeypatch.setattr(dd, "notify", lambda *a, **k: None)
    monkeypatch.setattr(dd, "print", lambda *a, **k: None, raising=False)


@pytest.fixture
def daemon_module():
    return dd
