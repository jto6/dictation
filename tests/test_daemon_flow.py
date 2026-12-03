"""End-to-end start -> audio -> stop flows with a fake mic and a stub model.

No real audio device, Whisper model, or typing: the stream is fake (tests
call audio_callback directly), the model returns canned segments, and
type_text records what would have been typed. Every runtime path is
redirected into tmp_path, so a live daemon's files are never touched.
"""

import time
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import dd

SR = dd.SAMPLE_RATE


class FakeStream:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def start(self):
        pass

    def stop(self):
        pass

    def close(self):
        pass


class StubModel:
    def __init__(self, text):
        self.text = text
        self.calls = 0

    def transcribe(self, path, **kwargs):
        self.calls += 1
        seg = SimpleNamespace(text=" " + self.text, start=0.0, end=1.0,
                              no_speech_prob=0.01, words=[])
        return iter([seg]), None


@pytest.fixture
def env(tmp_path, monkeypatch):
    state = tmp_path / "state"
    state.mkdir()
    for name, value in {
        "STATE_DIR": state,
        "AUDIO_FILE": state / "recording.wav",
        "LAST_AUDIO_FILE": state / "last-recording.wav",
        "LAST_RAW_AUDIO_FILE": state / "last-recording-raw.wav",
        "POST_CMD_FILE": state / "batch-post-cmd",
        "STAGE_FILE": state / "post-stage1.txt",
        "HISTORY_DIR": tmp_path / "history",
    }.items():
        monkeypatch.setattr(dd, name, value)
    typed, notes = [], []
    monkeypatch.setattr(dd, "type_text", lambda text, target_window_id=None: typed.append(text))
    monkeypatch.setattr(dd, "notify", lambda msg, urgency="normal": notes.append(msg))
    monkeypatch.setattr(dd.sd, "InputStream", FakeStream)
    monkeypatch.setattr(dd, "resolve_input_device", lambda device, query=None: (None, "fake mic"))
    monkeypatch.setattr(dd.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(stdout="", stderr="", returncode=0))
    monkeypatch.delenv("DICTATION_AUDIO_DEVICE", raising=False)
    return SimpleNamespace(typed=typed, notes=notes)


def feed(daemon, audio, block=1024):
    audio = audio.reshape(-1, 1).astype(np.float32)
    for i in range(0, len(audio), block):
        chunk = audio[i:i + block]
        daemon.audio_callback(chunk, len(chunk), None, None)


def tone(seconds, amp=0.3):
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


class StubLocalServer:
    """Stands in for LocalServer, transcribing with the daemon's test-only `model`."""

    def __init__(self, daemon):
        self.daemon = daemon

    def transcribe(self, path, **kwargs):
        segments, _ = self.daemon.model.transcribe(path, **kwargs)
        return list(segments), "stub"

    def warm(self):
        pass


def make_daemon(text="get commit the fix"):
    d = dd.DictationDaemon()
    d.model = StubModel(text)
    d.local = StubLocalServer(d)
    return d


def test_batch_types_replaced_text_and_records_history(env):
    d = make_daemon()
    assert d.start_recording() == "Recording"
    feed(d, tone(2))
    result = d.stop_recording()
    assert result == "OK: git commit the fix"
    assert env.typed == ["git commit the fix"]
    entry = d.history.recent(1)[0]
    assert entry["status"] == "typed" and entry["text"] == "git commit the fix"
    assert entry["mode"] == "batch" and entry["input"] == "fake mic"
    assert entry["duration_s"] == pytest.approx(2.0, abs=0.07)
    assert entry["audio"].endswith(".flac")


def test_batch_digital_silence_skips_transcription(env):
    d = make_daemon()
    d.start_recording()
    feed(d, np.zeros(SR * 2, dtype=np.float32))
    assert d.stop_recording() == "Mic silent"
    assert d.model.calls == 0 and env.typed == []
    assert any("silent" in n for n in env.notes)
    assert d.history.recent(1)[0]["status"] == "mic_silent"


def test_batch_no_callbacks_reports_no_audio(env):
    d = make_daemon()
    d.start_recording()
    assert d.stop_recording() == "No audio"
    assert any("no audio" in n for n in env.notes)
    assert d.history.recent(1)[0]["status"] == "no_audio"


def test_quiet_but_real_mic_is_transcribed(env):
    d = make_daemon("hello")
    d.start_recording()
    feed(d, tone(2, amp=0.004))  # speech RMS below the old fixed gate
    assert d.stop_recording() == "OK: hello"


def test_streaming_quiet_mic_produces_phrases(env, monkeypatch):
    """The bug this branch fixes: a quiet mic produced nothing in streaming mode.

    Silero can't be exercised on a synthetic tone, so the VAD is stubbed by
    a level-independent "speech if not zero" rule; the old RMS gate is
    checked to fail on the same audio.
    """
    d = make_daemon("first phrase")
    d.streaming_mode = True
    d.vad = lambda frame: 0.9 if np.max(np.abs(frame)) > 0 else 0.0
    d.vad.reset = lambda: None
    quiet = 0.004
    audio = np.concatenate([np.zeros(SR // 2), tone(1.0, quiet), np.zeros(SR * 3),
                            tone(1.0, quiet), np.zeros(SR // 2)])
    assert float(np.sqrt(np.mean(tone(1.0, quiet) ** 2))) < dd.SILENCE_THRESHOLD

    d.start_recording()
    feed(d, audio)
    assert d.stop_recording() == "Stopped"
    assert env.typed == ["first phrase ", "first phrase "]
    entry = d.history.recent(1)[0]
    assert entry["mode"] == "streaming" and entry["text"] == "first phrase first phrase"
    assert entry["duration_s"] == pytest.approx(len(audio) / SR, abs=0.07)


def test_repaste_types_history_entry(env):
    d = make_daemon("one")
    d.start_recording(); feed(d, tone(1)); d.stop_recording()
    d.model.text = "two"
    d.start_recording(); feed(d, tone(1)); d.stop_recording()
    env.typed.clear()
    assert d.repaste(2).startswith("Repasted #2")
    assert env.typed == ["one"]
    assert "No dictation #5" in d.repaste(5)


def test_missing_configured_device_falls_back_to_default(env, monkeypatch):
    def resolve(device, query=None):
        if device is None:
            return None, "laptop mic"
        raise dd.AudioDeviceError(f"no input device matches {device!r}")
    monkeypatch.setattr(dd, "resolve_input_device", resolve)
    monkeypatch.setattr(dd, "refresh_audio_devices", lambda: None)
    monkeypatch.setenv("DICTATION_AUDIO_DEVICE", "C930e")
    d = make_daemon()
    assert d.start_recording() == "Recording"
    assert d.stream.kwargs["device"] is None and d.device_name == "laptop mic"
    assert any("C930e" in n and "laptop mic" in n for n in env.notes)
    d.stop_recording()


def test_stream_open_failure_leaves_daemon_idle(env, monkeypatch):
    def boom(**kwargs):
        raise RuntimeError("device busy")
    monkeypatch.setattr(dd.sd, "InputStream", boom)
    d = make_daemon()
    assert d.start_recording().startswith("Mic error")
    assert d.recording is False


def test_watchdog_warns_when_no_audio_arrives(env, monkeypatch):
    monkeypatch.setattr(dd, "MIC_STALL_SECONDS", 0.3)
    d = make_daemon()
    d.start_recording()
    deadline = time.time() + 3
    while not d.mic_warned and time.time() < deadline:
        time.sleep(0.05)
    d.stop_recording()
    assert d.mic_warned
    assert any("no audio" in n for n in env.notes)


def test_streaming_final_phrase_typed_even_if_worker_already_exited(env):
    d = make_daemon("last words")
    d.streaming_mode = True
    d.vad = lambda frame: 0.9 if np.max(np.abs(frame)) > 0 else 0.0
    d.vad.reset = lambda: None
    d.start_recording()
    d.recording = False           # let the worker see "stopped" with an empty queue
    d.transcribe_thread.join(timeout=2)
    assert not d.transcribe_thread.is_alive()
    d.recording = True
    feed(d, tone(1.0))            # phrase still open at stop: only flush() releases it
    assert d.stop_recording() == "Stopped"
    assert env.typed == ["last words "]


def test_bulletize_records_cleaned_stage(env, monkeypatch):
    """A two-stage post-cmd's intermediate text lands in history as cleaned_text."""
    def fake_bulletize(argv, input, env, **kw):
        assert argv[:2] == ["bulletize", "--stdin"]
        with open(env["BULLETIZE_CLEANED_OUT"], "w") as f:
            f.write("Git commit the fix.\n")
        return SimpleNamespace(stdout="- Git commit the fix\n", stderr="", returncode=0)
    monkeypatch.setattr(dd.subprocess, "run", fake_bulletize)
    d = make_daemon()
    d.batch_post_cmd = ["bulletize", "--backend", "local"]
    d.start_recording()
    feed(d, tone(2))
    assert d.stop_recording() == "OK: - Git commit the fix"
    entry = d.history.recent(1)[0]
    assert entry["raw_text"] == "git commit the fix"
    assert entry["cleaned_text"] == "Git commit the fix."
    assert entry["post_cmd"] == "bulletize --backend local"


def test_stale_stage_file_is_not_reused(env, monkeypatch):
    """A wrapper that writes no stage file must not inherit the previous one."""
    dd.STAGE_FILE.write_text("stale text from last time")
    monkeypatch.setattr(dd.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(stdout="Cleaned.", stderr="", returncode=0))
    d = make_daemon()
    d.batch_post_cmd = ["text-clean"]
    d.start_recording()
    feed(d, tone(2))
    d.stop_recording()
    assert "cleaned_text" not in d.history.recent(1)[0]


def test_batch_warns_when_decoder_skips_a_long_stretch(env):
    d = make_daemon()
    segs = [SimpleNamespace(text=" first", start=40.0, end=41.0, no_speech_prob=0.01, words=[]),
            SimpleNamespace(text=" second", start=42.0, end=43.0, no_speech_prob=0.01, words=[])]
    d.model.transcribe = lambda path, **kw: (iter(segs), None)
    d.start_recording()
    feed(d, tone(2))
    d.stop_recording()
    entry = d.history.recent(1)[0]
    assert any("no text for 0.0-40.0s" in w for w in entry["warnings"])


def test_initial_prompt_is_prose_not_a_keyword_list():
    assert dd.INITIAL_PROMPT.count(",") < 8 and "." in dd.INITIAL_PROMPT
