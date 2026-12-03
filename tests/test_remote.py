"""Remote transcription: protocol, server handler, tunnel fallback, daemon routing.

The server side runs the real dictate-server.py handler on a loopback port
with a stub model. SSH is replaced by small shell commands that fail at once
(offline) or never finish (still connecting), so no test touches the network.
"""

import importlib.util
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from conftest import ROOT, dd

import remote_backend
import whisper_core
from remote_backend import RemoteBackend, RemoteNotReady, RemoteUnavailable

_spec = importlib.util.spec_from_file_location("dictate_server", ROOT / "dictate-server.py")
ds = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ds)


class StubService:
    """Stands in for WhisperService: canned segments, records what it was sent."""

    def __init__(self, text="hello from the server", protocol=None, hostname="gpu-box", fail=False):
        self.text = text
        self.protocol = protocol or whisper_core.PROTOCOL_VERSION
        self.hostname = hostname
        self.fail = fail
        self.calls = []

    def begin(self):
        pass

    def end(self):
        pass

    def health(self):
        return {"protocol": self.protocol, "model": "medium.en cuda/int8_float16",
                "hostname": self.hostname}

    def transcribe(self, options, audio, fmt):
        self.calls.append((options, audio, fmt))
        if self.fail:
            raise RuntimeError("CUDA exploded")
        word = SimpleNamespace(word=" hello", start=0.0, end=0.4, probability=0.9)
        seg = SimpleNamespace(text=" " + self.text, start=0.0, end=1.0,
                              no_speech_prob=0.02, avg_logprob=-0.1, words=[word])
        return {"segments": whisper_core.segments_to_json([seg]),
                "model": "medium.en cuda/int8_float16", "elapsed": 0.01}


@pytest.fixture
def server():
    """Start the real request handler on a free loopback port."""
    started = []

    def start(service):
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), ds.make_handler(service))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        started.append(httpd)
        return httpd.server_address[1]

    yield start
    for httpd in started:
        httpd.shutdown()
        httpd.server_close()


def free_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def make_backend(port, ssh_cmds=None, hosts=("lan", "wan")):
    """A backend whose 'ssh' for host h is ssh_cmds[h] (default: fail at once)."""
    logs = []
    backend = RemoteBackend(list(hosts), port, free_port(), log=logs.append)
    spawned = []
    cmds = ssh_cmds or {}

    def argv(host):
        spawned.append(host)
        return cmds.get(host, ["sh", "-c", f"echo 'ssh: Could not resolve hostname {host}' >&2; exit 255"])

    backend._ssh_argv = argv
    backend.logs, backend.spawned = logs, spawned
    return backend


@pytest.fixture
def wav(tmp_path):
    path = tmp_path / "clip.wav"
    t = np.arange(16000) / 16000
    sf.write(str(path), (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), 16000)
    return path


# --- protocol ------------------------------------------------------------------

def test_request_roundtrip():
    body = whisper_core.encode_request({"beam_size": 5, "initial_prompt": "a\nb é"}, b"AUDIO\nBYTES")
    options, audio, fmt = whisper_core.decode_request(body)
    assert options == {"beam_size": 5, "initial_prompt": "a\nb é"}
    assert audio == b"AUDIO\nBYTES"
    assert fmt == "flac"


def test_unknown_option_refused_both_ways():
    with pytest.raises(ValueError):
        whisper_core.encode_request({"model_path": "/etc"}, b"x")
    body = json.dumps({"options": {"model_path": "/etc"}}).encode() + b"\nxx"
    with pytest.raises(ValueError):
        whisper_core.decode_request(body)


def test_segments_roundtrip_keeps_fields_the_daemon_reads():
    word = SimpleNamespace(word=" hi", start=0.1, end=0.3, probability=0.8)
    seg = SimpleNamespace(text=" hi", start=0.0, end=0.5, no_speech_prob=0.1,
                          avg_logprob=-0.2, words=[word])
    out = whisper_core.segments_from_json(json.loads(json.dumps(whisper_core.segments_to_json([seg]))))
    assert out[0].text == " hi" and out[0].no_speech_prob == 0.1
    assert out[0].words[0].word == " hi" and out[0].words[0].end == 0.3


# --- server handler --------------------------------------------------------------

def test_server_health_and_bad_request(server):
    port = server(StubService())
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
        assert json.loads(r.read())["protocol"] == whisper_core.PROTOCOL_VERSION
    req = urllib.request.Request(f"http://127.0.0.1:{port}/transcribe", data=b"no header line",
                                 method="POST")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req)
    assert e.value.code == 400


# --- backend -------------------------------------------------------------------

def test_remote_transcribe_sends_lossless_audio(server, wav):
    service = StubService()
    backend = make_backend(server(service))
    backend.prepare()  # server already answers: no ssh needed
    segments, info = backend.transcribe(wav, max_wait_s=1.0, beam_size=5, language="en")
    assert backend.spawned == []
    assert segments[0].text.strip() == "hello from the server"
    assert segments[0].words[0].end == 0.4
    options, audio, fmt = service.calls[0]
    assert options == {"beam_size": 5, "language": "en"} and fmt == "flac"
    import io
    sent, _ = sf.read(io.BytesIO(audio), dtype="int16")
    original, _ = sf.read(str(wav), dtype="int16")
    assert np.array_equal(sent, original)
    assert "medium.en" in backend.status()


def test_offline_tries_each_host_then_backs_off(wav):
    backend = make_backend(free_port())
    backend.prepare()
    with pytest.raises(RemoteNotReady):
        backend.transcribe(wav, max_wait_s=2.0)
    assert backend.spawned == ["lan", "wan"]
    assert any("Could not resolve hostname wan" in m for m in backend.logs)
    # Within the back-off window, no new ssh is started.
    backend.prepare()
    assert backend.spawned == ["lan", "wan"]
    assert backend.status() == "remote down"


def test_connecting_tunnel_does_not_delay_streaming(wav):
    backend = make_backend(free_port(), ssh_cmds={"lan": ["sleep", "30"]})
    try:
        backend.prepare()
        start = time.monotonic()
        assert backend.wait_ready(0.0) is False
        assert time.monotonic() - start < 1.0
        assert backend.proc is not None and backend.proc.poll() is None  # left to finish connecting
        assert "connecting" in backend.status()
    finally:
        backend.close()
    assert backend.proc is None


def test_tunnel_survives_the_thread_that_started_it():
    # The daemon calls prepare() from a short-lived thread; the parent-death
    # signal must not fire when that thread ends.
    backend = make_backend(free_port(), ssh_cmds={"lan": ["sleep", "30"]})
    try:
        t = threading.Thread(target=backend.prepare)
        t.start()
        t.join()
        time.sleep(0.3)
        assert backend.proc is not None and backend.proc.poll() is None
    finally:
        backend.close()


def test_tunnel_up_but_server_silent_closes_and_backs_off(wav):
    backend = make_backend(free_port(), ssh_cmds={"lan": ["sleep", "30"]})
    backend.connect_timeout_s = 0  # treat the tunnel as fully connected already
    backend.prepare()
    backend.spawned_at -= 5
    assert backend.wait_ready(0.2) is False
    assert backend.proc is None
    assert time.monotonic() < backend.retry_at


def test_protocol_mismatch_falls_back(server, wav):
    backend = make_backend(server(StubService(protocol=999)))
    backend.prepare()
    with pytest.raises(RemoteNotReady):
        backend.transcribe(wav, max_wait_s=0.5)
    assert any("protocol 999" in m for m in backend.logs)


def test_server_on_this_machine_disables_remote(server, wav, monkeypatch):
    monkeypatch.setattr(remote_backend.socket, "gethostname", lambda: "gpu-box")
    backend = make_backend(server(StubService(hostname="gpu-box")))
    backend.prepare()
    assert backend.wait_ready(0.5) is False
    assert backend.status().startswith("remote off")


def test_server_error_is_unavailable_not_not_ready(server, wav):
    backend = make_backend(server(StubService(fail=True)))
    backend.prepare()
    with pytest.raises(RemoteUnavailable) as e:
        backend.transcribe(wav, max_wait_s=0.5)
    assert not isinstance(e.value, RemoteNotReady)
    assert "500" in str(e.value)


def test_ollama_only_through_our_own_tunnel(server):
    backend = make_backend(server(StubService()))
    backend.prepare()  # a server answered without our ssh: its Ollama port is unknown
    assert backend.ollama_host() is None


# --- daemon routing --------------------------------------------------------------

class StubModel:
    def __init__(self):
        self.calls = 0

    def transcribe(self, path, **kwargs):
        self.calls += 1
        return iter([SimpleNamespace(text=" local text", start=0.0, end=1.0,
                                     no_speech_prob=0.01, words=[])]), None


def daemon_with(backend):
    d = dd.DictationDaemon.__new__(dd.DictationDaemon)
    d.model, d.model_desc, d.last_model_desc = StubModel(), "medium.en cpu/int8", ""
    d.remote = backend
    return d


def test_daemon_prefers_remote(server, wav):
    backend = make_backend(server(StubService()))
    backend.prepare()
    d = daemon_with(backend)
    segments, _ = d._transcribe(wav, beam_size=5)
    assert segments[0].text.strip() == "hello from the server"
    assert d.model.calls == 0
    assert d.last_model_desc == "medium.en cuda/int8_float16 @ gpu-box"


def test_daemon_falls_back_to_local_on_server_error(server, wav):
    backend = make_backend(server(StubService(fail=True)))
    backend.prepare()
    d = daemon_with(backend)
    segments, _ = d._transcribe(wav, beam_size=5)
    assert segments[0].text.strip() == "local text"
    assert d.last_model_desc == "medium.en cpu/int8"


def test_daemon_falls_back_to_local_offline(wav):
    backend = make_backend(free_port())
    backend.prepare()
    d = daemon_with(backend)
    segments, _ = d._transcribe(wav, remote_wait_s=0.5, beam_size=5)
    assert segments[0].text.strip() == "local text"


@pytest.mark.parametrize("argv,expected", [
    (["text-clean", "--backend", "local", "-basic"], True),
    (["bulletize", "--backend=local"], True),
    (["text-clean", "-basic"], False),
    (["text-clean", "--backend", "anthropic"], False),
    (["text-clean", "--backend"], False),
])
def test_uses_ollama_backend(argv, expected):
    assert dd.uses_ollama_backend(argv) is expected


def test_make_remote_backend_respects_switches(monkeypatch):
    monkeypatch.setattr(dd, "REMOTE_ENABLED", True)
    monkeypatch.setattr(dd.socket, "gethostname", lambda: "laptop")
    monkeypatch.delenv("DICTATION_REMOTE_HOSTS", raising=False)
    monkeypatch.setenv("DICTATION_REMOTE", "0")
    assert dd.make_remote_backend() is None
    monkeypatch.setenv("DICTATION_REMOTE", "1")
    assert dd.make_remote_backend().ssh_hosts == dd.REMOTE_SSH_HOSTS
    monkeypatch.setenv("DICTATION_REMOTE_HOSTS", "a, b")
    assert dd.make_remote_backend().ssh_hosts == ["a", "b"]
    monkeypatch.setenv("DICTATION_REMOTE_HOSTS", "")
    assert dd.make_remote_backend() is None
    monkeypatch.delenv("DICTATION_REMOTE_HOSTS")
    monkeypatch.setattr(dd.socket, "gethostname", lambda: "study25")
    assert dd.make_remote_backend() is None
