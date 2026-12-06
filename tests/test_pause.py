"""Pausing a recording: one dictation, with nothing captured in between."""

import time

import numpy as np
import pytest

from conftest import dd
from test_daemon_flow import SR, FakeStream, env, feed, make_daemon, tone  # noqa: F401


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    monkeypatch.setattr(dd, "play_sound", lambda name: None)


def test_paused_recording_is_one_dictation(env):
    d = make_daemon("hello")
    d.start_recording()
    feed(d, tone(2))
    assert d.toggle_pause() == "Paused"
    feed(d, tone(5))  # the interruption
    assert d.toggle_pause() == "Resumed"
    feed(d, tone(1))
    assert d.stop_recording() == "OK: hello"
    assert d.model.calls == 1 and env.typed == ["hello"]
    assert len(d.history.recent(5)) == 1
    assert d.history.recent(1)[0]["duration_s"] == pytest.approx(
        3 + dd.PAUSE_JOIN_SECONDS, abs=0.07)


def test_pause_stops_the_mic_and_resume_restarts_it(env, monkeypatch):
    calls = []
    monkeypatch.setattr(FakeStream, "start", lambda self: calls.append("start"))
    monkeypatch.setattr(FakeStream, "stop", lambda self: calls.append("stop"))
    d = make_daemon()
    d.start_recording()
    d.toggle_pause()
    d.toggle_pause()
    assert calls == ["start", "stop", "start"]
    d.stop_recording()


def test_toggle_while_paused_finishes_the_dictation(env):
    d = make_daemon("hello")
    d.start_recording()
    feed(d, tone(2))
    d.toggle_pause()
    assert d.toggle() == "OK: hello"
    assert not d.paused and not d.recording
    d.start_recording()  # the next recording is not paused
    feed(d, tone(1))
    assert d.stop_recording() == "OK: hello"


def test_pause_when_idle_does_nothing(env):
    d = make_daemon()
    assert d.toggle_pause() == "Not recording"
    assert not d.paused and not d.recording


def test_failed_resume_keeps_earlier_audio(env, monkeypatch):
    d = make_daemon("hello")
    d.start_recording()
    feed(d, tone(2))
    d.toggle_pause()

    def unplugged(self):
        raise RuntimeError("device unavailable")
    monkeypatch.setattr(FakeStream, "start", unplugged)
    assert d.toggle_pause().startswith("Mic error")
    assert d.paused
    assert d.stop_recording() == "OK: hello"


def test_no_mic_warning_for_time_spent_paused(env, monkeypatch):
    monkeypatch.setattr(dd, "MIC_STALL_SECONDS", 0.8)
    d = make_daemon()
    d.start_recording()
    feed(d, tone(1))
    d.toggle_pause()
    time.sleep(1.5)
    assert not d.mic_warned
    d.toggle_pause()
    time.sleep(0.6)  # the watchdog has looked again; the mic has had < 0.8 s
    assert not d.mic_warned
    d.stop_recording()


def test_watchdog_still_warns_after_resume(env, monkeypatch):
    monkeypatch.setattr(dd, "MIC_STALL_SECONDS", 0.3)
    d = make_daemon()
    d.start_recording()
    feed(d, tone(1))
    d.toggle_pause()
    d.toggle_pause()
    deadline = time.time() + 3
    while not d.mic_warned and time.time() < deadline:
        time.sleep(0.05)
    assert d.mic_warned
    d.stop_recording()


def test_streaming_pause_types_the_open_phrase(env):
    d = make_daemon("a phrase")
    d.streaming_mode = True
    d.vad = lambda frame: 0.9 if np.max(np.abs(frame)) > 0 else 0.0
    d.vad.reset = lambda: None
    d.start_recording()
    feed(d, tone(1))
    d.toggle_pause()
    deadline = time.time() + 3
    while not env.typed and time.time() < deadline:
        time.sleep(0.05)
    assert env.typed == ["a phrase "]
    feed(d, tone(1))
    d.toggle_pause()
    feed(d, tone(1))
    d.stop_recording()
    assert env.typed == ["a phrase ", "a phrase "]
