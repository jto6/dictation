#!/usr/bin/env python3
"""
Whisper transcription server for dictation.

The dictation daemon never loads Whisper; it sends each recording here and
gets back segments with word timestamps, which it post-filters itself. Every
machine runs this server: the daemon uses this machine's, or the GPU
machine's (Study25) through an SSH tunnel when that one is reachable. See
dev-notes/remote-gpu.md.

install.sh runs it under systemd socket activation: systemd listens on
127.0.0.1:8765 and starts the server on the first request. With --idle-exit
(used on machines without a GPU) it exits after that many idle seconds, so the
model's memory goes back to the OS until the next request starts it again.

It listens on 127.0.0.1 only and has no authentication: SSH is the access
control for other machines. Do not bind it to a public interface.

Usage:
    ./start-dictation-server.sh [--port 8765] [--model medium.en] [--idle-exit 600]
"""

import argparse
import json
import os
import socket
import sys
import tempfile
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# Run directly, the shebang picks the system python3, which lacks the venv's
# packages. Re-exec under the venv's python, as dictate-daemon.py does.
_VENV_DIR = Path(__file__).resolve().parent / "venv"
if (__name__ == "__main__" and (_VENV_DIR / "bin" / "python3").exists()
        and Path(sys.prefix).resolve() != _VENV_DIR.resolve()):
    os.execv(str(_VENV_DIR / "bin" / "python3"),
             [str(_VENV_DIR / "bin" / "python3"), __file__, *sys.argv[1:]])

sys.path.insert(0, str(Path(__file__).resolve().parent))
import whisper_core  # noqa: E402

DEFAULT_PORT = 8765
DEFAULT_MODEL = "medium.en"
MAX_BODY_BYTES = 64 * 1024 * 1024  # ~30 min of 16 kHz FLAC; refuse anything bigger


def log(message: str):
    timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"[{timestamp}] {message}", flush=True)


class WhisperService:
    """The loaded model plus a lock: one GPU, one transcription at a time."""

    def __init__(self, model_size: str, device: str, compute_type: str, scratch_dir: Path):
        self.busy = 0                       # requests in progress
        self.last_activity = time.monotonic()
        self.activity_lock = threading.Lock()
        self.model_size = model_size
        self.scratch_dir = scratch_dir
        self.model, self.desc = whisper_core.load_whisper_model(
            model_size, device, compute_type, scratch_dir, log)
        self.lock = threading.Lock()
        self.hostname = socket.gethostname()

    def health(self) -> dict:
        return {"protocol": whisper_core.PROTOCOL_VERSION, "model": self.desc,
                "hostname": self.hostname}

    def begin(self):
        with self.activity_lock:
            self.busy += 1
            self.last_activity = time.monotonic()

    def end(self):
        with self.activity_lock:
            self.busy -= 1
            self.last_activity = time.monotonic()

    def idle_for(self) -> float:
        with self.activity_lock:
            return 0.0 if self.busy else time.monotonic() - self.last_activity

    def transcribe(self, options: dict, audio: bytes, fmt: str) -> dict:
        with tempfile.NamedTemporaryFile(suffix=f".{fmt}", dir=self.scratch_dir) as f:
            f.write(audio)
            f.flush()
            start = time.time()
            with self.lock:
                segments, _ = whisper_core.transcribe_with_cpu_fallback(
                    self.model, self.model_size, f.name, log, **options)
            elapsed = time.time() - start
        return {"segments": whisper_core.segments_to_json(segments),
                "model": self.desc, "elapsed": round(elapsed, 3)}


def make_handler(service: WhisperService):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _reply(self, code: int, payload: dict):
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            service.begin()
            try:
                self._get()
            finally:
                service.end()

        def do_POST(self):
            service.begin()
            try:
                self._post()
            finally:
                service.end()

        def _get(self):
            if self.path == "/health":
                self._reply(200, service.health())
            else:
                self._reply(404, {"error": "not found"})

        def _post(self):
            if self.path != "/transcribe":
                self._reply(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if length <= 0 or length > MAX_BODY_BYTES:
                self._reply(413 if length > 0 else 411, {"error": f"bad Content-Length {length}"})
                return
            body = self.rfile.read(length)
            try:
                options, audio, fmt = whisper_core.decode_request(body)
            except ValueError as e:
                self._reply(400, {"error": str(e)})
                return
            try:
                result = service.transcribe(options, audio, fmt)
            except Exception as e:
                log(f"Transcription failed: {e}")
                self._reply(500, {"error": str(e)})
                return
            text = " ".join(s["text"].strip() for s in result["segments"])
            log(f"Transcribed {len(audio)} bytes in {result['elapsed']:.2f}s: {text[:80]}")
            self._reply(200, result)

        def log_message(self, fmt, *args):
            pass  # one line per transcription above is enough

    return Handler


def systemd_socket():
    """The listening socket systemd passed us (socket activation), or None."""
    if os.environ.get("LISTEN_PID") != str(os.getpid()) or os.environ.get("LISTEN_FDS") != "1":
        return None
    for var in ("LISTEN_PID", "LISTEN_FDS", "LISTEN_FDNAMES"):
        os.environ.pop(var, None)
    return socket.socket(fileno=3)  # SD_LISTEN_FDS_START


def idle_watch(server, service, idle_exit: float):
    """Stop serving once nothing has happened for idle_exit seconds."""
    while True:
        time.sleep(min(30.0, idle_exit))
        if service.idle_for() >= idle_exit:
            log(f"Idle for {idle_exit:.0f}s; exiting to free the model's memory")
            server.shutdown()
            return


def main():
    parser = argparse.ArgumentParser(description="Whisper transcription server for remote dictation")
    parser.add_argument("--host", default="127.0.0.1",
                        help="address to bind (default 127.0.0.1; keep it local, SSH is the access control)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Whisper model size, or auto")
    parser.add_argument("--device", default="auto", help="auto, cuda or cpu")
    parser.add_argument("--compute-type", default="auto")
    parser.add_argument("--idle-exit", type=float, default=0,
                        help="exit after this many idle seconds (0 = never); "
                             "with socket activation the next request starts it again")
    args = parser.parse_args()

    scratch = Path(tempfile.gettempdir()) / "whisper-dictation-server"
    scratch.mkdir(parents=True, exist_ok=True)

    # Take systemd's socket before loading the model: requests that arrive
    # meanwhile wait in its backlog and are answered once the model is ready.
    sock = systemd_socket()
    service = WhisperService(args.model, args.device, args.compute_type, scratch)
    if sock is not None:
        server = ThreadingHTTPServer(sock.getsockname(), make_handler(service), bind_and_activate=False)
        server.socket.close()
        server.socket = sock
        where = f"{sock.getsockname()[0]}:{sock.getsockname()[1]} (socket-activated)"
    else:
        server = ThreadingHTTPServer((args.host, args.port), make_handler(service))
        where = f"{args.host}:{args.port}"
    server.daemon_threads = True
    if args.idle_exit > 0:
        threading.Thread(target=idle_watch, args=(server, service, args.idle_exit), daemon=True).start()
    idle = f", exits after {args.idle_exit:.0f}s idle" if args.idle_exit > 0 else ""
    log(f"Serving {service.desc} on {where} (protocol {whisper_core.PROTOCOL_VERSION}{idle})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        log("Server stopped")


if __name__ == "__main__":
    main()
