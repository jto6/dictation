# Whisper Dictation - Project Context

## Overview

This is a voice-to-text dictation solution for Linux that uses OpenAI's Whisper model (via faster-whisper) to transcribe speech and automatically type it at the cursor position.

## Architecture

The primary mode is **daemon mode** (`dictate-daemon.py`):

- Runs as a background process
- Never loads Whisper: it sends each recording to a Whisper server
  (`dictate-server.py`) and applies its own post-filters to the segments
  that come back. It uses Study25's server through an on-demand SSH tunnel
  when it can, else this machine's (socket-activated on 127.0.0.1:8765).
  See `dev-notes/remote-gpu.md`.
- Communicates via Unix socket at `/tmp/whisper-dictation/daemon.sock`
- Commands: `start`, `stop`, `toggle`, `pause`, `status`, `quit`

Alternative modes (less commonly used):

- `dictate-toggle.py` - Standalone toggle mode (loads model each time, slower)
- `dictate-ptt.py` - Push-to-talk using pynput (hold key to record)
- `dictate-evdev.py` - Push-to-talk using evdev (requires input group membership)

## Key Files

| File                        | Purpose                                                                   |
|-----------------------------|---------------------------------------------------------------------------|
| `dictate-daemon.py`         | Main daemon - handles recording, transcription, typing                    |
| `dictate-server.py`         | Whisper server; every machine runs one (`systemd/dictation-server.*`)     |
| `whisper_core.py`           | Model loading (CUDA fallback chain) and the server protocol               |
| `whisper_client.py`         | Server clients: local, and remote over an on-demand SSH tunnel            |
| `dev-notes/remote-gpu.md`   | Design of remote transcription and `--backend local` rewrites on Study25  |
| `start-dictation-daemon.sh` | Wrapper that activates venv and sets up library paths                     |
| `install.sh`                | Full installation script - creates venv, installs deps, sets up shortcuts |
| `setup-shortcut.sh`         | GNOME-specific keyboard shortcut and autostart setup                      |
| `replacements.txt`          | Post-transcription text replacements, hot-reloaded by the daemon          |
| `tests/`                    | pytest suite; fakes the mic, model and typing (`venv/bin/pytest`)         |
| `TODO.md`                   | Planned features (text-to-speech)                                         |

## Configuration

Daemon configuration is at the top of `dictate-daemon.py`:

```python
LOCAL_SERVER_PORT = 8765    # this machine's Whisper server
REMOTE_SSH_HOSTS = [...]    # GPU machine(s) to tunnel to; see dev-notes/remote-gpu.md
INITIAL_PROMPT = "..."      # Vocabulary hints for Whisper
AUDIO_DEVICE = None         # None, index, or name substring ("C930e"); env DICTATION_AUDIO_DEVICE overrides
HISTORY_ENABLED = True      # dictation history in ~/.local/share/whisper-dictation/
```

The model, device and compute type belong to the server: `DEFAULT_MODEL` in
`dictate-server.py` (`medium.en`), device and compute type auto-detected, and
overridable with `--model`, `--device`, `--compute-type` through `SERVER_ARGS`
in `install.sh`.

Text replacements are in `replacements.txt`, not in the code.

## Design Decisions & Watch Items

These are deliberate choices that aren't obvious from the code alone. They travel
with the repo so every machine running this tool shares the same context.

### GPU compute type: `int8_float16` (WATCH)

On CUDA the daemon prefers `int8_float16` over `float16` (see `detect_best_config`
and the CUDA load fallback chain in `whisper_core.py`).

- **Why:** with `float16`, `medium.en` silently dropped a spoken phrase
  ("effective at communicating") around a pause. `int8_float16` kept it at
  **identical speed**; `float32` (higher precision) *also* dropped it, so this is
  a borderline beam-search flip from the quantization path, not a precision ladder.
- **Caveat / what to watch:** this was validated on a **single** observed drop.
  It costs nothing in speed, so it's a safe default, but it is *not* proven
  universally better — a different clip could flip the other way. If word drops
  recur, revisit this choice.
- **How to diagnose a suspected drop:** the daemon saves both
  `last-recording-raw.wav` (original) and `last-recording.wav` (compressed) in
  `/tmp/whisper-dictation/`. Transcribe both with the **same** backend and diff;
  if they match, compression is not the cause. Then compare compute types
  (`float16` vs `int8_float16` vs `float32`) on the same audio — backend
  precision, not silence handling, has been the real culprit so far.

### Silence compression: only collapse genuinely long dead air

`compress_silence` leaves normal speech pauses untouched and only collapses
silence runs longer than `LONG_PAUSE_TRIGGER` (8s) down to `LONG_PAUSE_KEEP` (2s),
cutting from the middle so word edges are never clipped.

- **Why:** aggressively compressing every pause re-times natural speech and clips
  the quiet edges of real words, which measurably *degraded* transcription. Raw
  audio transcribed better than over-compressed audio in side-by-side tests.
- **History:** earlier versions added recovery/gap-fill re-transcription passes to
  repair this self-inflicted damage; those caused duplicate/hallucinated text and
  were removed. The single-pass conservative approach is intentional — do not
  reintroduce per-pause compression or secondary re-transcription passes.

### Mic gain normalization: `normalize_audio` (WATCH)

Before silence detection and Whisper transcription, `normalize_audio` scales the
audio up if the peak amplitude is below `NORMALIZE_THRESHOLD` (0.3). Target peak
after scaling is `NORMALIZE_TARGET` (0.7).

- **Why:** a quiet mic (peak ~0.038, -28 dBFS) has speech RMS well below
  `SILENCE_THRESHOLD` (0.01), so `compress_silence` classifies 99.6% of a real
  recording as dead air, triggers `LONG_PAUSE_TRIGGER`, and collapses the entire
  session to 2 seconds. `normalize_audio` brings the signal to a usable level
  before either check runs.
- **What to watch:** normalization amplifies background noise equally with speech.
  If transcription quality degrades on a noisy-but-quiet mic (hiss becomes
  prominent), lower `NORMALIZE_TARGET` or add a noise gate. On a clean-but-quiet
  mic (laptop/headset at max volume) this is a net win.
- **last-recording-raw.wav** always stores the pre-normalization signal so the
  true mic level is preserved for diagnostics.

### Window-end truncation: batch mode uses `vad_filter=True`

Batch mode transcribes with VAD enabled and deliberately gentle VAD parameters
(`VAD_THRESHOLD` 0.3, `VAD_SPEECH_PAD_MS` 600, `VAD_MIN_SILENCE_MS` 2000 — all
less aggressive than faster-whisper's 0.5 / 400ms defaults).

- **Why:** Whisper decodes in 30-second windows. It can truncate a window early —
  emitting a closing timestamp at the window edge after transcribing only part of
  it. faster-whisper sees `single_timestamp_ending` and does `seek += segment_size`
  (`transcribe.py:1071`), consuming the whole window and *skipping* the
  untranscribed remainder; the word-timestamp seek correction at line 1288 is
  explicitly bypassed in that branch. Several seconds of real speech vanish with
  no error, and `avg_logprob` stays excellent (-0.08 observed), so temperature
  fallback never triggers. Observed twice in one 124s recording: 6s and 13s of
  speech dropped, both exactly at a window boundary.
- **Evidence:** re-transcribing the same audio at 8 different window alignments
  (prepending 0–4.9s of silence), scoring 6 known phrases per run:
  `vad_filter=False` as shipped scored 37/48; `condition_on_previous_text=False`
  38/48; dropping the initial prompt 44/48; `vad_filter=True` **48/48** with zero
  stretched words. The non-VAD variants only ever moved the drop to a different
  spot — they are alignment luck, not fixes.
- **Why this does not contradict "don't discard audio":** the old
  `vad_filter=False` comment assumed VAD would eat real speech. At these settings
  it only removed genuine >1.5s pauses on the test recording and recovered *more*
  speech than the non-VAD path. `normalize_audio` already runs first, so VAD sees
  a healthy signal. If VAD still returns nothing, the daemon logs
  "VAD returned no speech" and retries with `vad_filter=False`.
- **How to spot a recurrence:** a truncation leaves the last decoded word
  stretched across the skipped audio. The daemon logs
  `WARNING: '<word>' spans ...s - speech was likely dropped here` for any word
  lasting `LONG_WORD_WARN` (3s) or more. That warning in `daemon.log` is the only
  trace this failure leaves — a 13.6s "it's" was the fingerprint that found it.

### Initial prompt: neutral prose, not a keyword list

`INITIAL_PROMPT` is one domain-neutral sentence ("Hello. This is a transcript of a
person speaking in full sentences, with proper punctuation and capitalization.").
Vocabulary correction lives in `replacements.txt`, not in the prompt, because
dictation here covers journaling and personal talk as well as technical work, and
a technical prompt biases every session.

- **Why:** with the old prompt, a bare list (`git commit --message, git push, ...,
  conda,`), `medium.en` skipped 35-60s of ordinary speech in a 194s recording: the
  first 37.7s and 39.1-74.3s produced no text. VAD, word timestamps, beam size and
  compute type made no difference; no prompt recovered all 259 words (the old prompt gave 142-146
  on GPU float16 and CPU int8 alike). `avg_logprob` and `no_speech_prob`
  looked healthy (-0.17, 0.07), and there was no long-word fingerprint.
- **Evidence:** speech-bearing VAD chunks left undecoded, 194s clip: old prompt
  61s (worst run 17s), neutral sentence 24s (2.1s), no prompt 23s (2.1s). On eight
  other recordings the neutral sentence stayed within 1s of the old prompt except
  where the old one lost more; the shorter-word dropouts of an empty prompt
  (20s vs 5s on one 166s clip) did not appear with the neutral sentence.
  Vocabulary biasing was not measured.
- **How to spot a recurrence:** the daemon logs `WARNING: no text decoded for
  A-Bs` when two segments are `SEGMENT_GAP_WARN` (10s) or more apart (silence over
  8s is already collapsed, so such a gap means skipped speech). The same text is
  in the history entry's `warnings`.
- **What to watch:** do not put terse token lists back in the prompt. If a term is
  persistently misheard, add a `wrong => right` line to `replacements.txt`.

### Trailing pad: must outlast VAD's min-silence

Before transcription the daemon appends `TAIL_PAD_SECONDS` of silence, derived as
`VAD_MIN_SILENCE_MS + VAD_SPEECH_PAD_MS + 0.5s` (3.1s at current settings).

- **Why:** VAD only closes a speech run after `VAD_MIN_SILENCE_MS` of silence.
  When the user stops recording right after their last word, the old 0.5s pad
  was too short, so the final run stayed open to the very end of the clip.
  Whisper then ended the segment early and stretched the last word over the
  final phrase. Observed: "...estate planning attorney and" with
  `'and' spans 25.0-30.1s`, losing "I need to find that independently." The
  VAD-trimmed audio was only 25.3s, so this is *not* the 30s window bug above,
  even though it leaves the same long-word fingerprint.
- **Evidence:** on that recording, any pad of ≥1.5s total recovered the phrase
  (VAD chunk end moved from 30.55s, the clip end, to 29.43s); 0.5s dropped it
  with and without the initial prompt.
- **What to watch:** if you raise `VAD_MIN_SILENCE_MS` or `VAD_SPEECH_PAD_MS`,
  the pad grows automatically; keep it derived, not hard-coded. The pad also
  reaches the rare no-VAD fallback, where trailing silence can invite a
  "Thank you." hallucination; `drop_trailing_high_nsp` handles that today.

### Focused-window detection on GNOME Wayland needs the bundled extension

`gnome-extension/dictation-focus@local/` is a ~40-line GNOME Shell extension
that exports the focused window's WM_CLASS on the session bus
(`org.local.DictationFocus.GetFocused`). `_focused_wm_class_gnome` in the daemon
queries it; `_is_terminal_focused_wayland` tries it before the Sway and xdotool
paths.

- **Why:** GNOME Wayland exposes the focused window to no normal client.
  XWayland never sets `_NET_ACTIVE_WINDOW` (so `xdotool getactivewindow` fails
  for *every* window, not just Wayland-native ones),
  `org.gnome.Shell.Introspect.GetWindows` and `GetRunningApplications` return
  `AccessDenied`, `org.gnome.Shell.Eval` returns `(false, '')` since GNOME 41,
  Mutter implements no wlr-foreign-toplevel protocol, and AT-SPI is off by
  default. Extension code runs inside gnome-shell, so it can just read
  `global.display.focus_window`.
- **What it fixes:** without it every app looked like a non-terminal, so
  terminals got `ydotool type` instead of clipboard paste — risking dropped
  characters on long dictations, and turning each `\n` into a real Enter that
  *executes* the line at a shell prompt.
- **Installation is login-gated:** GNOME Shell only scans for new extensions at
  login and cannot be restarted on Wayland (`ReloadExtension` is deprecated and
  errors). After `install.sh` copies it, log out and back in, then
  `gnome-extensions enable dictation-focus@local`.
- **Degradation is silent by design:** the probe returns None when the
  extension is missing or a GNOME upgrade disabled it (`shell-version` in
  `metadata.json` — bump it after a major upgrade), and the daemon falls back to
  its previous behavior after logging the reason once.
- **Keep it tiny:** it runs in the gnome-shell process, where a fault takes down
  the whole session. One method, one property read, no signals, no timers.

### Started over SSH: adopt the desktop session's display

A daemon started from an SSH shell inherits `XDG_SESSION_TYPE=tty` and no
`DISPLAY`/`XAUTHORITY`, so every `xdotool`/`xclip` call fails and each dictation
ends in `Paste error ... returned non-zero exit status 1`. `adopt_graphical_env`
copies the display variables (`GRAPHICAL_ENV_VARS`) from
`systemctl --user show-environment`, where GNOME imports them at login. It runs
at startup and again before every paste, so a daemon started before login
recovers once the user logs in. If no session exists anywhere, the daemon logs
`WARNING: no graphical session` and skips the paste; the text is still in the
history for `repaste`.

### ydotool 0.x vs 1.x `key` syntax

`ydotool key` changed syntax at 1.0: 1.x takes `keycode:state` pairs (`29:1`
presses left ctrl), 0.x takes key-name sequences (`ctrl+shift+v`). The daemon
detects which one is installed (`ydotool_key_syntax`, from `ydotool key --help`)
and builds arguments to match via `_ydotool_combo`.

- **Why:** ydotool 0.1.8 (what Ubuntu 24.04 ships) does not reject a `29:0`
  argument. Its key-name lookup misses and it falls back to the argument's
  first character, so `reset_modifier_keys` typed **`24511`** — the leading
  digits of 29, 42, 56, 125, 126 — at the cursor after every dictation. Silent,
  exit status 0, nothing in the log.
- **Modifier reset is skipped on 0.x:** that version cannot send a release
  without a press, so `key ctrl` would *tap* ctrl. Leaving a stuck modifier
  alone is the lesser evil.
- **What to watch:** any new `ydotool key` call must go through
  `_ydotool_combo` and add its key to `YDOTOOL_KEYS`. `ydotool type` is
  unaffected — its syntax is the same in both versions.

### Streaming phrase detection: Silero VAD, not an RMS gate

Streaming mode splits phrases with `PhraseSegmenter`, scoring each 32ms frame
with Silero (`StreamingVAD`, the ONNX model bundled with faster-whisper, run
one frame at a time with its LSTM state carried across calls). The fixed
`SILENCE_THRESHOLD` RMS gate is only a fallback for when Silero fails to load.

- **Why:** the RMS gate ran on the raw, unnormalized signal, so a quiet mic
  (the same peak ~0.038 case `normalize_audio` handles in batch) never crossed
  it, and streaming mode typed **nothing**. On a real 93s recording scaled to
  that level, the gate found 2% of frames as speech (69% at normal level);
  Silero found 53% (55% at normal level). Simulated segmentation at the quiet
  level gave 2 phrases / 4.4s of audio from the gate vs. 19 phrases / 72s
  from Silero.
- **Evidence it doesn't hurt normal mics:** transcribing that recording phrase
  by phrase (base.en) and diffing against a whole-clip transcription, Silero
  segmentation missed 6 whole-clip words vs. 8 for the RMS gate at normal
  level, and 15 at the quiet level (where the gate produced none).
- **Pre-roll:** a phrase opens after `STREAM_START_SECONDS` of speech and
  includes `STREAM_PREROLL_SECONDS` before it, so quiet word onsets are not
  clipped (the gate started phrases at the first loud block).
- **Hysteresis:** opening needs `STREAM_VAD_START` (0.4), staying in a phrase
  needs only `STREAM_VAD_HOLD` (0.25), so trailing-off words don't end a phrase.
- **Pause timing is stream time** (frames consumed), not wall clock; `pause_s`
  still counts from the phrase close, so `PAUSE_PUNCTUATION_THRESHOLD` keeps
  its meaning.
- **Batch mode is unchanged.** This only affects streaming segmentation.

### Pause keeps one recording

`pause` (Super+C) stops the input stream but leaves `recording` True, so the
audio on both sides of an interruption is transcribed and rewritten together.
That is the point: `text-clean -structure` should lay out the whole dictation,
not each piece. `toggle` while paused finishes the dictation. The stream is
stopped rather than closed, the mic watchdog ignores paused time, and resuming
re-prepares the Whisper server, since a long pause outlives the SSH tunnel.

### Mic health: say "mic problem", not "no speech"

A watchdog thread warns once per recording if no audio callbacks arrive for
`MIC_STALL_SECONDS`, or if the peak stays below `DEAD_MIC_PEAK` (1e-4, digital
silence, typical of a muted input) for `DEAD_MIC_CHECK_SECONDS`. At stop, a
batch recording of digital silence is not sent to Whisper (it would only
hallucinate) and reports "Mic silent". Every notification names the input.

- `DEAD_MIC_PEAK` is far below any real mic's noise floor, so a quiet but
  working mic (peak 0.004 in tests) is never flagged.

### Input device by name, with fallback

`AUDIO_DEVICE` / `DICTATION_AUDIO_DEVICE` may be a name substring, resolved at
each recording start by `resolve_input_device`. PortAudio only knows devices
present at process start, so a failed lookup triggers one rescan
(`refresh_audio_devices`, between recordings only). If the device is still
missing the daemon records from the default input and says so: recording from
the wrong mic is better than not recording.

### Dictation history

Each recording appends a line to `~/.local/share/whisper-dictation/history.jsonl`
(status, text, raw text before post-processing, model, input, peak, long-word
warnings) and keeps the raw audio as FLAC for `HISTORY_AUDIO_DAYS`. Use it to
recover a mis-pasted dictation (`repaste N`) and as test material for the
watch items above: unlike `last-recording-raw.wav`, it isn't overwritten by
the next dictation. It holds everything you dictated, so it's on local disk
under your home directory, not in the repo.

### Before/after samples for tuning post-processing

`save-edit [N]` pairs the clipboard (your hand-edited version) with dictation #N
and appends it to `edits.jsonl` next to the history: `raw_text` (Whisper),
`cleaned_text` (bulletize's text-clean stage), `ai_text` (what was typed),
`edited_text` (what you wanted), and `post_cmd`. Each line stands alone, so the
file is a test set for comparing prompts and models.

- **Why:** bulletize output usually needed heavy restructuring by hand, and it
  wasn't clear whether the model, the prompt, or the text-clean stage was at fault.
- **Intermediate stage:** the daemon sets `BULLETIZE_CLEANED_OUT` to
  `/tmp/whisper-dictation/post-stage1.txt`; the bulletize wrapper (in
  `~/dev/claudecode_workflows/bin/`) tees its text-clean output there. The file is
  deleted before each run, so a wrapper that doesn't write it records nothing.
- **Analysis:** the `/analyze-edits` Claude Code command (in
  `~/dev/claudecode_workflows/commands/`) turns the samples into prompt, model,
  and pipeline recommendations, and logs each round in `dev-notes/rewrite-tuning.md`.

## Runtime State

All runtime files are in `/tmp/whisper-dictation/`:

- `daemon.sock` - Unix socket for IPC
- `daemon.pid` - Daemon process ID
- `daemon.log` - Log file
- `recording.wav` - Temporary audio file (deleted after transcription)

Persistent history is in `~/.local/share/whisper-dictation/` (`history.jsonl`, `edits.jsonl`, `audio/*.flac`).

## Dependencies

Core Python packages (installed via pip):

- `faster-whisper` - Whisper implementation using CTranslate2
- `sounddevice` - Audio recording
- `soundfile` - WAV file handling
- `numpy` - Audio data processing

GPU support (optional):

- `nvidia-cudnn-cu12` - CUDA Deep Neural Network library

System dependencies:

- `xdotool` - Types text at cursor position (X11)
- `wtype` - Alternative for Wayland
- `notify-send` - Desktop notifications

## Common Tasks

### Adding a new transcription replacement
Add a `wrong => correct` line to `replacements.txt`. The daemon reloads it on
the next dictation; no restart. Order matters (specific before general).

### Running the tests
`venv/bin/pip install -r requirements-dev.txt` once, then `venv/bin/pytest`.
The tests never touch the live daemon's socket or files.

### Recovering a dictation
`./dictate-daemon.py history` lists recent dictations; `repaste N` types one again.
Running `./dictate-daemon.py` directly re-execs itself under `venv/bin/python3`
(the shebang's system python3 lacks the dependencies). It skips the wrapper's
cuDNN library paths, so start the daemon itself via `start-dictation-daemon.sh`.

### Saving a corrected dictation
Edit the output, copy it, then `./dictate-daemon.py save-edit` (latest dictation)
or `save-edit N`. It works without the daemon running.

### Choosing the microphone
`./dictate-daemon.py devices` lists inputs and shows what the setting resolves to.

### Changing the keyboard shortcut
Run `./setup-shortcut.sh '<New>shortcut'` or edit GNOME settings manually.

### Debugging transcription issues
Check `/tmp/whisper-dictation/daemon.log` for transcription output and timing.

### Testing without the daemon
Use `dictate-toggle.py` directly - it loads the model each time but is simpler to debug.

## Desktop Integration

The `.desktop` files use `__INSTALL_DIR__` as a placeholder that gets replaced with the actual installation path by `install.sh` or `setup-shortcut.sh` when copying to:

- `~/.config/autostart/` (for daemon autostart)
- `~/.local/share/applications/` (for desktop launchers)
