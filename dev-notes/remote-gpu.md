# Whisper servers: transcribing locally or on Study25's GPU

Designed and implemented 2026-12-03.

## Goal

The laptop has no NVIDIA GPU: it runs `medium.en` on the CPU (17.6s to 26s
for a 72s clip) and its Ollama has no models. Study25 has an RTX 4070 (12 GB)
and the Ollama models. Dictation still starts on the laptop with Super+Z and
still types on the laptop, but the models run on Study25 whenever it can be
reached.

The laptop is often offline or cannot reach Study25. Every path works without
Study25, and the offline case stays fast and quiet.

## Architecture: the daemon is a client, every machine runs a server

The daemon never loads Whisper. Every machine runs `dictate-server.py`, and
the daemon sends each recording to the first server that can take it:

1. Study25's server, through an SSH tunnel the daemon opens on demand.
2. This machine's server on 127.0.0.1:8765.

There is one way to transcribe (send audio to a server, post-filter the
segments that come back) used in two places. An earlier version kept a
Whisper model inside the daemon as the offline fallback. That made three
paths (in-process, local server, remote server) and, on Study25, two copies
of `medium.en` in VRAM (the daemon's and the server's), so it was replaced.

On Study25 itself, the daemon has no remote: `REMOTE_SERVER_HOSTNAME`
("Study25") turns the tunnel off, and its local server is the GPU one.

## Routing

| Work                                 | Study25 reachable           | Study25 unreachable                     |
|--------------------------------------|-----------------------------|-----------------------------------------|
| Whisper transcription                | Study25 server, `medium.en` | This machine's server, `medium.en`      |
| Rewrite, default (Anthropic) backend | Laptop calls Anthropic API  | Laptop calls Anthropic API              |
| Rewrite, `--backend local`           | Study25 Ollama via tunnel   | Unchanged from before (see below)       |

Only the `(local)` entries in `dictate-pick` (`text-clean --backend local ...`,
`bulletize --backend local ...`) involve Study25 for rewriting. The Anthropic
path never touches Study25.

When Study25 is unreachable, a `--backend local` rewrite behaves exactly as it
did before this change: the daemon leaves `OLLAMA_HOST` unset, so
`llm-rewrite` uses `http://localhost:11434`, the laptop's Ollama. If that has
no suitable model or is not running, the wrapper fails and the daemon types
the raw transcript with its usual "Rewrite failed" notification.

## Components

### `dictate-server.py`: the Whisper server

- Loads one model (`DEFAULT_MODEL` `medium.en`; device and compute type
  auto-detected, so `int8_float16` on CUDA and `int8` on CPU) and serializes
  requests with a lock.
- `POST /transcribe`: body is one JSON header line
  (`{"options": {...}, "format": "flac"}`), a newline, then the audio. Options
  are limited to `ALLOWED_OPTIONS` (what the daemon sends); anything else is a
  400. The response holds segments with `text`, `start`, `end`,
  `no_speech_prob`, `avg_logprob` and word timestamps, which
  `segments_from_json` turns back into objects the daemon reads like
  faster-whisper's, plus the model description.
- `GET /health`: protocol version, model description and hostname.
- Listens on 127.0.0.1 only, without authentication; SSH is the access
  control for other machines.
- A generic server (speaches, whisper.cpp `whisper-server`) was rejected
  because it returns only text and would lose the per-segment data the
  daemon's fixes depend on.

### Socket activation and idle exit

`install.sh` installs two systemd user units, generated from `systemd/`:

- `dictation-server.socket`: systemd listens on 127.0.0.1:8765 and starts the
  service on the first connection. The server takes the listening socket
  (`LISTEN_FDS`) before loading its model, so a request that started it waits
  in the backlog and is answered once the model is ready (about 3s for
  `medium.en` on CPU).
- `dictation-server.service`: runs `start-dictation-server.sh` (which puts
  the venv's cuDNN on the library path).

On a machine without a GPU the server runs with `--idle-exit 600` and exits
after 10 minutes with no request. The model's memory goes back to the OS, and
the next request starts it again. This needs a process exit: CTranslate2's
`unload_model()` was measured to free almost nothing (RSS 1272 MB loaded,
1219 MB after unloading, 1925 MB after reloading), and the laptop has no swap,
so idle model memory would otherwise stay resident. When the laptop is using
Study25, its own server is never started at all.

On a GPU machine the service is also enabled at login and runs without
`--idle-exit`, so the model is always loaded. Study25 has linger enabled, so
it runs without a login.

### `whisper_core.py`: model loading and protocol

Model loading (CUDA fallback chain, `int8_float16` preference, validation),
the CPU-on-OOM retry, and the wire protocol. Only the server loads models.
The daemon owns the transcribe options and every post-filter (VAD retry,
long-word and gap warnings, `drop_trailing_high_nsp`, replacements), so the
tuning in `CLAUDE.md` behaves identically whichever server ran the model.

### `whisper_client.py`: the clients

- `ServerClient`: HTTP for one server. Sends audio as 16-bit FLAC, which is
  lossless against the 16-bit WAV the daemon writes, so a server gets
  bit-identical samples.
- `LocalServer`: this machine's server. Its timeout allows 120s for a model
  load plus 1s per second of audio (CPU speed). `warm()` sends a background
  `/health` so systemd starts the server and the model loads while the user
  speaks.
- `RemoteBackend`: the SSH tunnel to Study25 and the client behind it (next
  section). `ollama_host()` returns the forwarded Ollama URL if the daemon's
  own tunnel is up and Ollama answers; a foreign tunnel on the Whisper port
  says nothing about the Ollama port, so it is not used for rewrites.
- Every failure is a `ServerUnavailable`. `RemoteNotReady` (offline, still
  connecting, backing off) is the remote's quiet case: already logged once,
  and the daemon moves on to the local server.

### Daemon (`dictate-daemon.py`)

- `_transcribe()` tries the remote, then the local server. All three Whisper
  calls (batch, VAD-empty retry, streaming phrases) go through it.
- At recording start it starts the tunnel and, when the remote is known to be
  down (backing off, disabled, or not configured), warms the local server.
- If no server can transcribe, it notifies once per recording ("Whisper
  server not running (run ./install.sh)") and records the history entry with
  status `no_server` instead of `no_speech`.
- History records the model that actually transcribed, e.g.
  `medium.en cuda/int8_float16 @ Study25` or `medium.en cpu/int8`.
- `_run_post_processor` sets `OLLAMA_HOST` to the tunnel only for
  `--backend local` post-cmds (`uses_ollama_backend`) and only when
  `ollama_host()` returns a URL.
- `status` adds the remote state: `remote up (...)`, `remote connecting
  (host)`, `remote idle` (no tunnel; the next recording will try one),
  `remote unavailable, using local (retry in Ns)` (backing off after a
  failure), or `remote off (...)`.
- The daemon starts in about a second, since it loads no model.

### `llm-rewrite` (claudecode_workflows)

Its cached Ollama model choice used one file for every host. With rewrites
alternating between Study25 (`gemma3:12b`) and the laptop's Ollama, a cached
remote model would be requested from the laptop. The cache file name now
includes a hash of `OLLAMA_HOST`.

## Transport: an on-demand SSH tunnel owned by the daemon

There is no always-on tunnel service on the laptop. A restart-on-failure
systemd unit would retry endlessly while offline. The daemon starts the tunnel
only when a dictation needs it.

1. On recording start, if the daemon has no live tunnel, it spawns
   `ssh -N` to the first host in `REMOTE_SSH_HOSTS`, forwarding Study25's
   8765 (Whisper) and 11434 (Ollama) to laptop ports 18765 and 21434.
   Connecting overlaps with speaking, so a working tunnel adds no wait.
2. If that ssh exits (unknown host, refused, timeout), the next host is tried
   at once. When all have failed, the daemon skips the remote for
   `RETRY_AFTER_S` (60s) so an offline laptop does not spawn ssh on every
   dictation.
3. On recording stop, the daemon checks `/health` through the tunnel:
   - Healthy (trusted for 30s): transcribe on Study25.
   - ssh already gone: use the local server at once.
   - Still connecting: wait at most 1.5s (batch) or not at all (streaming),
     then use the local server and leave the tunnel connecting for the next
     request.
   - ssh connected but nothing answers behind it (server stopped): close the
     tunnel and back off, so the wait is not paid on every dictation.
4. The tunnel stays up between dictations and is closed after 15 minutes with
   no use. If the link drops, ssh exits and the next recording tries again.
5. ssh runs with `PR_SET_PDEATHSIG`, so the kernel stops it if the daemon
   dies. That signal fires when the thread that forked the child exits, not
   the process, and `prepare()` runs in a short-lived thread, so every ssh is
   started from one long-lived spawner thread (`RemoteBackend._popen`). The
   first version forked from the calling thread and lost the tunnel the
   moment `prepare()` returned.

The ssh options are passed on the command line, not through a dedicated
`~/.ssh/config` entry, and override the host entry: `BatchMode=yes` (never
prompt), `ConnectTimeout=3`, `ExitOnForwardFailure=yes`,
`ServerAliveInterval=10` with `ServerAliveCountMax=2` (a dead link is noticed
in about 20s), and `ControlMaster=no` (its own connection). The hosts are the
existing OSconfig entries `Study25ext` (via j6server.synology.me) and
`Study25` (LAN). External comes first because, away from home, the lookup of
the LAN name `Study25` took 4s to fail.

The laptop's local server (8765) and the tunnel's local ends (18765, 21434)
use different ports, so they never collide with each other or with the
laptop's own Ollama (11434).

## Configuration

At the top of `dictate-daemon.py`:

```python
LOCAL_SERVER_PORT = 8765
REMOTE_ENABLED = True
REMOTE_SSH_HOSTS = ["Study25ext", "Study25"]
REMOTE_SERVER_HOSTNAME = "Study25"
REMOTE_WHISPER_PORT = 18765
REMOTE_OLLAMA_PORT = 21434
REMOTE_BATCH_WAIT_S = 1.5
REMOTE_STREAMING_WAIT_S = 0.0
```

Environment overrides: `DICTATION_REMOTE=0` disables remote use;
`DICTATION_REMOTE_HOSTS=a,b` replaces the host list (empty disables).

Server: `DEFAULT_MODEL` in `dictate-server.py`, and `SERVER_ARGS` in
`install.sh` (`--model`, `--device`, `--compute-type`, `--idle-exit`).

## Measurements (2026-12-03, laptop away from home)

- Tunnel via `Study25ext` ready in about 1s.
- 72s clip on Study25: 795 KB of FLAC, 2.06s round trip, 0.91s on the
  server.
- Same clip on the laptop's server (`medium.en cpu/int8`), socket-activated
  from stopped: 20.7s including the 2.8s model load (17.6s transcribing);
  the server then exited after its idle timeout. The Study25 and laptop
  transcripts differed only in punctuation (the compute types differ).
- `text-clean --backend local -basic` through the tunnel: 3.1s with
  `gemma3:12b`.

## Deployment

On every machine, after pulling: `./install.sh`. It installs and enables the
socket, generates the service with this checkout's path and the right
`SERVER_ARGS`, restarts a running server on the new code, asks it for
`/health` and prints the answer. On a GPU machine it also enables the service
at login and warns if linger is off.

Logs: `journalctl --user -u dictation-server` ("Serving medium.en
cuda/int8_float16 on 127.0.0.1:8765 (socket-activated)"). On the client,
`./start-dictation-daemon.sh status` shows the remote state, and
`/tmp/whisper-dictation/daemon.log` has a `Remote:` or `Local server:` line
for each transcription.

Server and daemon must run the same `PROTOCOL_VERSION`; on a mismatch with
Study25 the daemon logs it and uses the local server until both are updated.

## Tests

`tests/test_remote.py` runs the real server handler on loopback ports with a
stub model and replaces ssh with commands that fail at once or never finish.
It covers the protocol, lossless audio transfer, a request waiting in the
backlog while a server loads, `LISTEN_PID` checking, idle exit and request
activity, host fallback and back-off, not delaying streaming for a connecting
tunnel, the tunnel outliving the thread that started it, a silent server
behind a live tunnel, protocol mismatch, same-machine detection, falling back
from remote to local server, no server at all, and `--backend local`
detection. `tests/test_daemon_flow.py` gives the daemon a stub local server.

## Possible later additions

- Notify once when dictation switches between Study25 and the local server.
- The standalone modes (`dictate-toggle.py`, push-to-talk, evdev) still load
  their own models; they could become server clients too.
