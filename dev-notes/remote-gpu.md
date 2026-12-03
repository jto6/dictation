# Remote GPU: transcribing and rewriting on Study25

Designed and implemented 2026-12-03.

## Goal

The laptop has no NVIDIA GPU: it runs `medium.en` on the CPU (26s for a 72s
clip) and its Ollama has no models. Study25 has an RTX 4070 (12 GB) and the
Ollama models. Dictation still starts on the laptop with Super+Z and still
types on the laptop, but the models run on Study25 whenever it can be reached.

The laptop is often offline or cannot reach Study25. Every path works without
Study25, and the offline case stays fast and quiet.

## Routing

| Work                                 | Study25 reachable           | Study25 unreachable                     |
|--------------------------------------|-----------------------------|-----------------------------------------|
| Whisper transcription                | Study25 server, `medium.en` | The laptop's own model, as before       |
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

### `whisper_core.py`: shared model code and protocol

Model loading (CUDA fallback chain, `int8_float16` preference, validation),
the CPU-on-OOM retry, and the wire protocol, moved out of `dictate-daemon.py`
so the daemon and the server use the same code. The daemon still owns the
transcribe options and every post-filter (VAD retry, long-word and gap
warnings, `drop_trailing_high_nsp`, replacements), so the tuning in
`CLAUDE.md` behaves identically whichever machine ran the model.

### `dictate-server.py`: the Whisper server on Study25

- Loads the model once (`medium.en cuda/int8_float16`, 1.7s) and serializes
  requests with a lock.
- `POST /transcribe`: body is one JSON header line
  (`{"options": {...}, "format": "flac"}`), a newline, then the audio. Options
  are limited to `ALLOWED_OPTIONS` (what the daemon sends); anything else is a
  400. The response holds segments with `text`, `start`, `end`,
  `no_speech_prob`, `avg_logprob` and word timestamps, which
  `segments_from_json` turns back into objects the daemon reads like
  faster-whisper's.
- `GET /health`: protocol version, model description and hostname.
- Listens on 127.0.0.1 only, without authentication; SSH is the access control.
- A generic server (speaches, whisper.cpp `whisper-server`) was rejected
  because it returns only text and would lose the per-segment data the
  daemon's fixes depend on.
- Started by `start-dictation-server.sh` (adds the venv's cuDNN to the library
  path) from the user unit `systemd/dictation-server.service`. Study25 has
  linger enabled, so it runs without a login.

### `remote_backend.py`: the tunnel and the client

`RemoteBackend` owns the SSH tunnel and talks to the server. Every way it can
fail ends in `RemoteUnavailable`, and the daemon transcribes locally.

- `prepare()`, when recording starts (in a thread, so it never delays the
  "Recording" notification): if nothing answers on the local port, spawn the
  ssh tunnel. If something already answers (a manual tunnel, an orphan from a
  crashed daemon), use it.
- `transcribe()`, when audio is ready: wait for the tunnel at most
  `REMOTE_BATCH_WAIT_S` (1.5s) in batch mode and not at all
  (`REMOTE_STREAMING_WAIT_S` = 0) for streaming phrases, then send the audio
  as 16-bit FLAC. The local model reads the same 16-bit WAV, so the server
  gets bit-identical samples. Request timeout is 15s plus half the audio
  length.
- `ollama_host()`, before a `--backend local` rewrite: the forwarded Ollama
  URL if the daemon's own tunnel is up and Ollama answers, else None. A
  foreign tunnel on the Whisper port says nothing about the Ollama port, so
  it is not used for rewrites.
- `RemoteNotReady` (offline, still connecting, backing off) is already logged
  by the backend; other `RemoteUnavailable` errors (server 500, dropped
  connection mid-request) get a "transcribing locally" line in the daemon log.

### Daemon changes (`dictate-daemon.py`)

- `_transcribe()` tries the remote backend first and falls back to
  `_transcribe_local()`. All three Whisper calls (batch, VAD-empty retry,
  streaming phrases) go through it.
- History records the model that actually transcribed, e.g.
  `medium.en cuda/int8_float16 @ Study25` or `medium.en cpu/int8`.
- `_run_post_processor` sets `OLLAMA_HOST` to the tunnel only for
  `--backend local` post-cmds (`uses_ollama_backend`) and only when
  `ollama_host()` returns a URL.
- `status` adds the remote state: `remote up (...)`, `remote connecting
  (host)`, `remote down`, or `remote off (...)`.
- The tunnel is closed when the daemon stops.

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
   `ssh -N` to the first host in `REMOTE_SSH_HOSTS`. Connecting overlaps with
   speaking, so a working tunnel adds no wait.
2. If that ssh exits (unknown host, refused, timeout), the next host is tried
   at once. When all have failed, the daemon skips remote use for
   `RETRY_AFTER_S` (60s) so an offline laptop does not spawn ssh on every
   dictation.
3. On recording stop, the daemon checks `/health` through the tunnel:
   - Healthy (trusted for 30s): transcribe on Study25.
   - ssh already gone: go local at once.
   - Still connecting: wait at most 1.5s (batch) or not at all (streaming),
     then go local and leave the tunnel connecting for the next request.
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

Ports: Whisper server 8765 on Study25, reached at laptop port 18765; Ollama
11434 on Study25, reached at laptop port 21434 so it does not collide with the
laptop's own Ollama.

### Running on Study25 itself

The same daemon code runs on Study25, where remote use would only add a hop.
`make_remote_backend()` returns None when the hostname is
`REMOTE_SERVER_HOSTNAME` ("Study25"). As a second guard, a `/health` answer
whose hostname is this machine's disables remote use for the daemon's life.

## Configuration

At the top of `dictate-daemon.py`:

```python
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

## Measurements (2026-12-03, laptop away from home)

- Tunnel via `Study25ext` ready in about 1s.
- 72s clip: 795 KB of FLAC, 2.06s round trip, 0.91s on the server. The
  laptop's `medium.en cpu/int8` took 26.2s. The transcripts differed only in
  three punctuation marks (the compute types differ).
- `text-clean --backend local -basic` through the tunnel: 3.1s with
  `gemma3:12b`.

## Deployment

On Study25 (after the commits reach it):

```bash
cd ~/dev/dictation && git pull
mkdir -p ~/.config/systemd/user
ln -sf ~/dev/dictation/systemd/dictation-server.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now dictation-server
journalctl --user -u dictation-server -f    # "Serving medium.en cuda/... on 127.0.0.1:8765"
```

The server holds its own copy of `medium.en` next to Study25's dictation
daemon (about 1.5 GB of VRAM each) and the Ollama model.

On the laptop: restart the daemon (`./start-dictation-daemon.sh stop`, then
Super+Z). `./start-dictation-daemon.sh status` shows the remote state, and
`/tmp/whisper-dictation/daemon.log` has a `Remote:` line for each tunnel
event and each remote transcription.

Server and daemon must run the same `PROTOCOL_VERSION`; on a mismatch the
daemon logs it and stays local until both are updated.

## Tests

`tests/test_remote.py` runs the real server handler on a loopback port with a
stub model and replaces ssh with commands that fail at once or never finish.
It covers the protocol, lossless audio transfer, host fallback and back-off,
not delaying streaming for a connecting tunnel, a silent server behind a live
tunnel, the tunnel outliving the thread that started it, protocol
mismatch, same-machine detection, server errors falling back
to the local model, and `--backend local` detection.

## Possible later additions

- Study25's own daemon could use the server over `localhost` so only one copy
  of `medium.en` sits in VRAM.
- Notify once when dictation switches between remote and local.
