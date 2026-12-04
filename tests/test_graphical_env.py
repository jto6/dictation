"""A daemon started over SSH adopts the desktop session's display variables."""

import pytest

from conftest import dd

SSH_ENV = {"XDG_SESSION_TYPE": "tty"}
SESSION_ENV = {
    "DISPLAY": ":1",
    "XAUTHORITY": "/run/user/1000/gdm/Xauthority",
    "XDG_SESSION_TYPE": "x11",
    "XDG_CURRENT_DESKTOP": "ubuntu:GNOME",
    "PATH": "/usr/bin",
}


@pytest.fixture
def env(monkeypatch):
    for var in dd.GRAPHICAL_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    for k, v in SSH_ENV.items():
        monkeypatch.setenv(k, v)
    session = {}
    monkeypatch.setattr(dd, "_systemd_user_env", lambda: dict(session))
    return session


class TestHasGraphicalEnv:
    def test_x11(self):
        assert dd.has_graphical_env({"XDG_SESSION_TYPE": "x11", "DISPLAY": ":0"})

    def test_wayland(self):
        assert dd.has_graphical_env({"XDG_SESSION_TYPE": "wayland", "WAYLAND_DISPLAY": "wayland-0"})

    def test_ssh_tty(self):
        assert not dd.has_graphical_env({"XDG_SESSION_TYPE": "tty"})

    def test_session_type_without_display(self):
        assert not dd.has_graphical_env({"XDG_SESSION_TYPE": "x11"})


def test_adopts_session_env_over_ssh(env):
    env.update(SESSION_ENV)
    assert dd.adopt_graphical_env()
    assert dd.os.environ["DISPLAY"] == ":1"
    assert dd.os.environ["XAUTHORITY"] == "/run/user/1000/gdm/Xauthority"
    assert dd.os.environ["XDG_SESSION_TYPE"] == "x11"
    assert dd.os.environ["PATH"] != "/usr/bin"  # only display variables are copied


def test_leaves_working_env_alone(env, monkeypatch):
    monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
    monkeypatch.setenv("DISPLAY", ":0")
    env.update(SESSION_ENV)
    assert dd.adopt_graphical_env()
    assert dd.os.environ["DISPLAY"] == ":0"


def test_no_session_anywhere(env):
    assert not dd.adopt_graphical_env()
    assert "DISPLAY" not in dd.os.environ


def test_type_text_skips_paste_without_display(env, monkeypatch):
    calls = []
    monkeypatch.setattr(dd.subprocess, "run", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(dd, "_paste_x11", lambda text: calls.append(text))
    dd.type_text("hello")
    assert calls == []
    assert "no graphical session" in dd.LOG_FILE.read_text()
