"""Clients for the Whisper server (dictate-server.py), local and remote.

The dictation daemon never loads Whisper itself. Every machine runs
dictate-server.py, socket-activated by systemd on 127.0.0.1:8765, and the
daemon sends each recording to the first server that can take it:

    RemoteBackend  Study25's server through an SSH tunnel the daemon opens on
                   demand, so an offline laptop runs no retry loop or service
    LocalServer    this machine's server; systemd starts it on the first
                   request, and on a CPU machine it exits when idle so the
                   model's ~1.2 GB is returned to the OS

See dev-notes/remote-gpu.md for the design.

    start recording -> RemoteBackend.prepare(): spawn `ssh -N -L ...`;
                       LocalServer.warm() when the remote is known down
    stop recording  -> RemoteBackend.transcribe() if the tunnel came up in
                       time, else LocalServer.transcribe()
    idle            -> the tunnel is closed after IDLE_CLOSE_S without use

Every failure ends in ServerUnavailable, so the caller has one thing to handle.
"""

import ctypes
import io
import json
import queue
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request

import soundfile as sf

import whisper_core


class ServerUnavailable(Exception):
    """This server can't take the request (refused, timed out, errored)."""


class RemoteNotReady(ServerUnavailable):
    """No usable remote right now (offline, connecting, backing off). Already logged."""


class ServerClient:
    """HTTP client for one dictate-server.py endpoint."""

    def __init__(self, url: str):
        self.url = url

    def health(self, timeout: float) -> dict | None:
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=timeout) as r:
                return json.loads(r.read())
        except (OSError, ValueError):
            return None

    def transcribe(self, audio_file, timeout_fn, **options):
        """POST the audio; returns (segments, model description, stats dict).

        timeout_fn(duration_s) gives the request timeout. Raises ServerUnavailable.
        """
        audio, sr = sf.read(str(audio_file), dtype="int16")
        duration = len(audio) / sr
        # 16-bit FLAC is lossless against the 16-bit WAV the daemon writes.
        buf = io.BytesIO()
        sf.write(buf, audio, sr, format="FLAC", subtype="PCM_16")
        body = whisper_core.encode_request(options, buf.getvalue())
        req = urllib.request.Request(
            self.url + "/transcribe", data=body, method="POST",
            headers={"Content-Type": "application/octet-stream"})
        start = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=timeout_fn(duration)) as r:
                result = json.loads(r.read())
        except urllib.error.HTTPError as e:
            try:
                detail = json.loads(e.read()).get("error", "")
            except Exception:
                detail = ""
            raise ServerUnavailable(f"server error {e.code}: {detail}") from e
        except (OSError, ValueError) as e:
            raise ServerUnavailable(f"request to {self.url} failed: {e}") from e
        stats = {"kb": len(body) // 1024, "duration": duration,
                 "round_trip": time.monotonic() - start, "server": result.get("elapsed", 0.0)}
        return whisper_core.segments_from_json(result["segments"]), result.get("model", "?"), stats


class LocalServer:
    """This machine's dictate-server.py, socket-activated on 127.0.0.1:8765.

    A request to a stopped server makes systemd start it; the request then
    waits in the socket's backlog while the model loads, so the timeout must
    cover a model load (3s for medium.en on CPU, minutes on first download).
    """

    LOAD_ALLOWANCE_S = 120.0

    def __init__(self, port: int, log=print):
        self.client = ServerClient(f"http://127.0.0.1:{port}")
        self.log = log

    def transcribe(self, audio_file, **options):
        """Returns (segments, model description). Raises ServerUnavailable."""
        # CPU transcription runs at ~0.4x real time (26s for a 72s clip).
        segments, desc, stats = self.client.transcribe(
            audio_file, lambda d: self.LOAD_ALLOWANCE_S + 1.0 * d, **options)
        self.log(f"Local server: {stats['duration']:.1f}s of audio in {stats['round_trip']:.2f}s "
                 f"(server {stats['server']:.2f}s)")
        return segments, desc

    def warm(self):
        """Start the server (and its model load) in the background; never blocks."""
        threading.Thread(target=self.client.health, args=(self.LOAD_ALLOWANCE_S,),
                         daemon=True).start()


# Resolved here, in the parent: the forked child must not load libraries,
# since the daemon is multi-threaded and dlopen's locks may be held at fork.
try:
    _prctl = ctypes.CDLL("libc.so.6", use_errno=True).prctl
except (OSError, AttributeError):
    _prctl = None
_PR_SET_PDEATHSIG = 1


def _die_with_parent():
    """preexec_fn: have the kernel SIGTERM the child if the daemon dies.

    Without it a crashed daemon would leave the ssh tunnel running. The signal
    fires when the *thread* that forked the child exits, not the process, so
    children must be started from a thread that lives as long as the daemon
    (RemoteBackend._popen).
    """
    if _prctl is not None:
        _prctl(_PR_SET_PDEATHSIG, signal.SIGTERM)


class RemoteBackend:
    # Seconds a failed attempt keeps us from trying again, so an offline
    # laptop does not spawn ssh on every dictation.
    RETRY_AFTER_S = 60.0
    # Close the tunnel after this long with no transcription.
    IDLE_CLOSE_S = 900.0
    # A healthy /health answer is trusted this long before re-checking.
    HEALTH_TTL_S = 30.0

    def __init__(self, ssh_hosts, whisper_port: int, ollama_port: int, *,
                 remote_whisper_port: int = 8765, remote_ollama_port: int = 11434,
                 connect_timeout_s: int = 3, log=print):
        self.ssh_hosts = list(ssh_hosts)
        self.whisper_port = whisper_port
        self.ollama_port = ollama_port
        self.remote_whisper_port = remote_whisper_port
        self.remote_ollama_port = remote_ollama_port
        self.connect_timeout_s = connect_timeout_s
        self.log = log

        self.lock = threading.RLock()
        self.proc: subprocess.Popen | None = None
        self.spawned_at = 0.0          # monotonic time the current ssh was started
        self.host_index = 0           # which ssh host the current attempt uses
        self.retry_at = 0.0           # monotonic time before which we don't try
        self.healthy_until = 0.0      # monotonic time the last good /health is trusted to
        self.last_used = time.monotonic()
        self.server_desc = ""         # e.g. "medium.en cuda/int8_float16 @ Study25"
        self.disabled_reason = ""     # set once if remote use is pointless (same host)
        self._last_failure = ""
        self._reaper = None
        self._spawn_q: queue.Queue = queue.Queue()
        self._spawner = None
        self.client = ServerClient(self.whisper_url)

    # --- URLs ----------------------------------------------------------------

    @property
    def whisper_url(self) -> str:
        return f"http://127.0.0.1:{self.whisper_port}"

    @property
    def ollama_url(self) -> str:
        return f"http://127.0.0.1:{self.ollama_port}"

    # --- tunnel ----------------------------------------------------------------

    def _ssh_argv(self, host: str) -> list:
        # Options are given here rather than in ~/.ssh/config so the tunnel
        # behaves the same whatever the host entry says. They override it.
        return [
            "ssh", "-N",
            "-o", "BatchMode=yes",               # never prompt; fail instead
            "-o", f"ConnectTimeout={self.connect_timeout_s}",
            "-o", "ExitOnForwardFailure=yes",    # a taken local port is a failure, not a half tunnel
            "-o", "ServerAliveInterval=10",
            "-o", "ServerAliveCountMax=2",       # notice a dead link in ~20s
            "-o", "ControlMaster=no",            # own connection, not a shared master
            "-o", "ControlPath=none",
            "-L", f"{self.whisper_port}:127.0.0.1:{self.remote_whisper_port}",
            "-L", f"{self.ollama_port}:127.0.0.1:{self.remote_ollama_port}",
            host,
        ]

    def _popen(self, argv: list) -> subprocess.Popen:
        """Start argv from the backend's long-lived spawner thread.

        prepare() runs in a short-lived thread; forking ssh there would get it
        SIGTERMed by _die_with_parent as soon as that thread returned.
        """
        if self._spawner is None or not self._spawner.is_alive():
            self._spawner = threading.Thread(target=self._spawn_loop, daemon=True,
                                             name="remote-ssh-spawner")
            self._spawner.start()
        done: queue.Queue = queue.Queue(maxsize=1)
        self._spawn_q.put((argv, done))
        ok, value = done.get()
        if not ok:
            raise value
        return value

    def _spawn_loop(self):
        while True:
            argv, done = self._spawn_q.get()
            try:
                done.put((True, subprocess.Popen(
                    argv,
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE, text=True,
                    preexec_fn=_die_with_parent,
                )))
            except Exception as e:
                done.put((False, e))

    def _spawn(self):
        host = self.ssh_hosts[self.host_index]
        try:
            self.proc = self._popen(self._ssh_argv(host))
            self.spawned_at = time.monotonic()
            self.log(f"Remote: connecting to {host}")
        except OSError as e:
            self.proc = None
            self._fail(f"cannot run ssh: {e}")

    def _reap_exited(self) -> bool:
        """If the ssh child has exited, record why and try the next host.

        Returns True when no tunnel process is running afterwards.
        """
        if self.proc is None:
            return True
        if self.proc.poll() is None:
            return False
        try:
            err = (self.proc.stderr.read() or "").strip().splitlines()
        except Exception:
            err = []
        host = self.ssh_hosts[self.host_index]
        reason = err[-1] if err else f"exit {self.proc.returncode}"
        self.proc = None
        self.healthy_until = 0.0
        if self.host_index + 1 < len(self.ssh_hosts):
            self.log(f"Remote: {host} failed ({reason}); trying next host")
            self.host_index += 1
            self._spawn()
            return self.proc is None
        self._fail(f"{host}: {reason}")
        return True

    def _fail(self, reason: str):
        self.retry_at = time.monotonic() + self.RETRY_AFTER_S
        self.healthy_until = 0.0
        self.host_index = 0
        if reason != self._last_failure:
            self.log(f"Remote unavailable ({reason}); transcribing locally, "
                     f"next try in {self.RETRY_AFTER_S:.0f}s or later")
            self._last_failure = reason

    def _close_tunnel(self, why: str):
        if self.proc is not None and self.proc.poll() is None:
            self.log(f"Remote: closing tunnel ({why})")
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None
        self.healthy_until = 0.0
        self.host_index = 0

    def _ensure_reaper(self):
        if self._reaper is None or not self._reaper.is_alive():
            self._reaper = threading.Thread(target=self._idle_reaper, daemon=True)
            self._reaper.start()

    def _idle_reaper(self):
        while True:
            time.sleep(30)
            with self.lock:
                if self.proc is None:
                    return
                if time.monotonic() - self.last_used >= self.IDLE_CLOSE_S:
                    self._close_tunnel(f"idle {self.IDLE_CLOSE_S / 60:.0f} min")
                    return

    def close(self):
        with self.lock:
            self._close_tunnel("daemon stopping")

    # --- health ----------------------------------------------------------------

    def _get_health(self, timeout: float) -> dict | None:
        return self.client.health(timeout)

    def _accept_health(self, health: dict) -> bool:
        """Check a /health answer; disable remote use if it is pointless."""
        if health.get("protocol") != whisper_core.PROTOCOL_VERSION:
            self._fail(f"server speaks protocol {health.get('protocol')}, "
                       f"we speak {whisper_core.PROTOCOL_VERSION}; update both to the same commit")
            return False
        if health.get("hostname") == socket.gethostname():
            # The daemon is running on the server's own machine: its local
            # model is already the GPU one, so the tunnel adds nothing.
            self.disabled_reason = "server is this machine"
            self.log("Remote: server is this machine; remote transcription disabled")
            self._close_tunnel("same machine")
            return False
        self.server_desc = f"{health.get('model', '?')} @ {health.get('hostname', '?')}"
        self.healthy_until = time.monotonic() + self.HEALTH_TTL_S
        self._last_failure = ""
        return True

    # --- public API ----------------------------------------------------------

    def prepare(self):
        """Start connecting in the background. Called when recording starts; never blocks long."""
        with self.lock:
            self.last_used = time.monotonic()
            if self.disabled_reason or time.monotonic() < self.retry_at:
                return
            if self.proc is not None and not self._reap_exited():
                return  # tunnel already running or connecting
            # Something else (a manual tunnel, an orphan from a crashed daemon)
            # may already be serving the port; use it rather than fight it.
            health = self._get_health(timeout=0.2)
            if health is not None:
                self._accept_health(health)
                return
            self._spawn()
            self._ensure_reaper()

    def wait_ready(self, max_wait_s: float) -> bool:
        """True if the server can be used now, waiting up to max_wait_s for a connecting tunnel."""
        deadline = time.monotonic() + max_wait_s
        while True:
            with self.lock:
                if self.disabled_reason:
                    return False
                now = time.monotonic()
                if now < self.healthy_until:
                    return True
                tunnel_gone = self._reap_exited()
                if tunnel_gone and now < self.retry_at:
                    return False
            # Probe outside the lock: it can take up to its timeout.
            health = self._get_health(timeout=0.5)
            with self.lock:
                if health is not None:
                    return self._accept_health(health)
                if tunnel_gone:
                    # No tunnel and nothing listening: the server is not reachable.
                    self._fail("no tunnel")
                    return False
            if time.monotonic() >= deadline:
                with self.lock:
                    alive = self.proc is not None and self.proc.poll() is None
                    connecting = time.monotonic() - self.spawned_at < self.connect_timeout_s + 2
                    if alive and connecting:
                        # Still connecting; leave it to finish for the next request.
                        if max_wait_s > 0:
                            self.log("Remote: tunnel not ready in time; transcribing this one locally")
                    else:
                        # SSH is up but nothing answers behind it (server
                        # stopped): stop paying the wait on every dictation.
                        self._close_tunnel("server not answering")
                        self._fail("server not answering through the tunnel")
                return False
            time.sleep(0.1)

    def transcribe(self, audio_file, *, max_wait_s: float, **options):
        """Transcribe on the remote server; returns (segments, model description).

        Raises RemoteNotReady if there is no usable server now, and
        ServerUnavailable if the request itself fails.
        """
        if not self.wait_ready(max_wait_s):
            raise RemoteNotReady(self._last_failure or "not ready")
        try:
            # Upload time dominates on a slow link; the GPU needs well under 1s.
            segments, desc, stats = self.client.transcribe(
                audio_file, lambda d: 15.0 + 0.5 * d, **options)
        except ServerUnavailable:
            with self.lock:
                self.healthy_until = 0.0
            raise
        with self.lock:
            self.last_used = time.monotonic()
        self.log(f"Remote: {stats['kb']} KB, {stats['duration']:.1f}s of audio, "
                 f"round trip {stats['round_trip']:.2f}s (server {stats['server']:.2f}s)")
        return segments, self.server_desc or desc

    def known_down(self) -> bool:
        """True when the remote will not be tried for the next recording."""
        with self.lock:
            return bool(self.disabled_reason) or time.monotonic() < self.retry_at

    def ollama_host(self) -> str | None:
        """The forwarded Ollama URL if the tunnel is up and Ollama answers, else None."""
        with self.lock:
            if self.disabled_reason or self.proc is None or self.proc.poll() is not None:
                # Only a tunnel we own forwards Ollama; a foreign one on the
                # Whisper port says nothing about the Ollama port.
                return None
        try:
            with urllib.request.urlopen(self.ollama_url + "/api/version", timeout=1.0) as r:
                r.read()
        except OSError:
            return None
        with self.lock:
            self.last_used = time.monotonic()
        return self.ollama_url

    def status(self) -> str:
        with self.lock:
            if self.disabled_reason:
                return f"remote off ({self.disabled_reason})"
            if time.monotonic() < self.healthy_until:
                return f"remote up ({self.server_desc})"
            if self.proc is not None and self.proc.poll() is None:
                return f"remote connecting ({self.ssh_hosts[self.host_index]})"
            wait = self.retry_at - time.monotonic()
            if wait > 0:
                return f"remote unavailable, using local (retry in {wait:.0f}s)"
            return "remote idle"
