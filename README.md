# Whisper Dictation

Voice-to-text dictation for Linux using Whisper with optional GPU acceleration. Press a keyboard shortcut to start recording, speak, press again to transcribe and auto-type the result at your cursor position.

## Features

- **Fast transcription** - ~0.3s for 50 seconds of audio with GPU (RTX 4070), or a few seconds on CPU
- **Toggle-based recording** - Press shortcut to start, press again to stop and transcribe
- **Daemon + server** - The daemon records and types; a Whisper server (local, or a GPU machine's over SSH) transcribes
- **Technical vocabulary** - Optimized for programming terms (git, Linux, Python, etc.)
- **Customizable replacements** - Fix common transcription errors
- **Desktop notifications** - Visual feedback for recording state
- **Auto-types result** - Text appears at cursor position via xdotool

## Requirements

- **Python 3.8+**
- **Linux** (tested on Ubuntu with GNOME)
- **xdotool** (for typing text) - `sudo apt install xdotool`
- **libnotify** (for notifications) - usually pre-installed
- **Audio input device** (microphone)

### For GPU Acceleration (Optional)

- **NVIDIA GPU** with CUDA support
- **NVIDIA driver** (580+ recommended)

## Installation

### Quick Install

```bash
# Clone the repository
git clone https://github.com/yourusername/dictation.git
cd dictation

# Run the installer
./install.sh
```

The install script automatically:

- Creates a Python virtual environment
- Installs dependencies (faster-whisper, sounddevice, etc.)
- Detects NVIDIA GPU and installs cuDNN for acceleration
- Configures GPU or CPU mode appropriately
- Sets up keyboard shortcuts (GNOME) - **Super+Z** to toggle, **Super+X** for mode picker, **Super+C** to pause
- Configures autostart so the daemon starts on login

### Manual Install

If you prefer manual installation:

```bash
cd dictation

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install faster-whisper sounddevice soundfile numpy

# For GPU support (NVIDIA only - skip for CPU-only)
pip install nvidia-cudnn-cu12

# Make scripts executable
chmod +x *.py *.sh

# Run setup script (GNOME desktop)
./setup-shortcut.sh
```

## Usage

### Basic Usage

1. **Press Super+Z** - Recording starts (notification appears)
2. **Speak** your message
3. **Press Super+Z** again - Stops, transcribes, and types at cursor

If you are interrupted, press **Super+C** to pause and Super+C again to resume. Nothing is recorded while paused, and the parts are transcribed and rewritten together as one dictation. Super+Z while paused finishes the dictation.

On a machine without a GPU, the local Whisper server starts on demand and stops after 10 idle minutes, so the first dictation after a pause waits ~3 seconds for the model to load. On a GPU machine it stays loaded.

### Choosing a Mode

Press **Super+X** to open the mode picker (`dictate-pick`). A rofi/zenity menu lets you choose the recording mode and post-processing command in one step:

- **streaming** — transcribes phrases in real-time as you speak, no rewriting
- **batch + text-clean** — records until you stop, then cleans up the text
- **batch + bulletize** — records until you stop, then formats as bullet points
- **batch + raw** — records until you stop, typed as-is with no rewriting

The selection is remembered and shown at the top of the menu on the next open. After picking, press Super+Z to start recording with the new mode.

### Manual Commands

```bash
# Start daemon manually
./start-dictation-daemon.sh start

# Toggle recording
./start-dictation-daemon.sh toggle

# Pause or resume the recording
./start-dictation-daemon.sh pause

# Check status
./start-dictation-daemon.sh status

# Stop daemon
./start-dictation-daemon.sh stop

# Show recent dictations (numbered, 1 = latest)
./start-dictation-daemon.sh history [n]

# Type dictation #n again at the cursor (default: the latest)
./start-dictation-daemon.sh repaste [n]

# Save your edited version of dictation #n from the clipboard (default: the latest)
./start-dictation-daemon.sh save-edit [n]
```

### Dictation History

Every recording is appended to `~/.local/share/whisper-dictation/history.jsonl`
with its text, duration, mode, model, input device and any warnings. The raw
audio is kept alongside as FLAC for 7 days (`HISTORY_AUDIO_DAYS`; set it to 0
to keep no audio, or `HISTORY_ENABLED = False` to turn history off). Use it to
recover a dictation that went to the wrong window, or to re-test a recording
that transcribed badly.

### Improving Bulletize and Text-Clean Results

If you often rework what bulletize or text-clean produces, save your corrected
version each time. Each save records what the AI produced next to what you
actually wanted. A handful of these pairs is the evidence needed to improve the
results: they show whether the prompt, the model, or the cleanup step that runs
before bulletizing is responsible, and the best pairs can become examples in the
prompt itself.

To save a pair:

1. Dictate with a bulletize or text-clean mode as usual.
2. Edit the typed result until it is what you wanted.
3. Select and copy your edited version.
4. Run `./start-dictation-daemon.sh save-edit` (or `save-edit N` for an older
   dictation, numbered as in `history`).

The command confirms what it saved in the terminal and with a notification. It
refuses to save if the clipboard is empty or unchanged from what the AI typed,
so a forgotten copy step does not store a useless pair. The daemon does not
need to be running.

Each pair is one line in `~/.local/share/whisper-dictation/edits.jsonl`:

| Field          | Contents                                                  |
|----------------|-----------------------------------------------------------|
| `raw_text`     | What Whisper heard, after replacements                    |
| `cleaned_text` | Output of bulletize's cleanup stage (bulletize only)      |
| `ai_text`      | What was typed                                            |
| `edited_text`  | Your corrected version                                    |
| `post_cmd`     | The mode used, e.g. `bulletize --backend local -journal`  |

Comparing `raw_text` to `cleaned_text` shows what the cleanup stage changed;
comparing `cleaned_text` to `ai_text` shows what the bullet stage did. To review
the latest pair:

```bash
tail -1 ~/.local/share/whisper-dictation/edits.jsonl | jq -r '.ai_text, "-----", .edited_text'
```

Tips for useful samples:

- Edit to what you would really keep, not a quick touch-up. The gap between
  `ai_text` and `edited_text` is what gets measured.
- Save a variety: short and long dictations, and different modes.
- Five to ten pairs are enough to start comparing models and prompts.

Like the history, this file holds what you dictated and stays on local disk.

#### Analyzing the samples

Once you have a few pairs, run `/analyze-edits` in Claude Code (from any
directory). The command lives in `~/dev/claudecode_workflows/commands/`
(the same repo as the `bulletize` and `text-clean` wrappers), and its
`install.zsh` links it into `~/.claude/commands/`. It:

- works out what you keep fixing, and whether the cleanup stage or the bullet
  stage causes it
- replays your saved transcripts through prompt, pipeline, and model variants,
  and compares each result with your edited version
- recommends changes and records each round in `dev-notes/rewrite-tuning.md`

Narrow it with an argument: `/analyze-edits bulletize` or
`/analyze-edits since 2026-12-15`. It asks before sending any sample to a
cloud model and before changing the production prompts.

## Customization

### Custom Keyboard Shortcut

```bash
# Use different shortcuts (toggle, mode-picker, pause)
./setup-shortcut.sh '<Super>F9' '<Super>F10' '<Super>F11'
./setup-shortcut.sh '<Ctrl><Alt>d' '<Ctrl><Alt>m' '<Ctrl><Alt>p'
```

### Fix Transcription Errors

Add a line to `replacements.txt` (the format is documented at the top of the file):

```
get commit => git commit
lennox => Linux
"slash " => /
```

The daemon picks up the change on the next dictation; no restart is needed.
If a line doesn't parse, `daemon.log` says which one and the previous rules
stay in effect.

### Choose the Microphone

By default the system's default input is used. To pin a specific mic, set
`AUDIO_DEVICE` in `dictate-daemon.py`, or `DICTATION_AUDIO_DEVICE` in the
environment (per machine), to part of the device's name, e.g. `C930e`. Names
survive reboots and replugging; device numbers don't.

```bash
./start-dictation-daemon.sh devices   # list inputs and show what the setting resolves to
```

If the configured mic is missing, the daemon records from the default input
and tells you so in a notification.

### Add Technical Vocabulary

Edit the `INITIAL_PROMPT` in `dictate-daemon.py` to add terms Whisper should recognize:

```python
INITIAL_PROMPT = """
git commit --message, git push, Linux, Ubuntu, Python,
# Add your terms here:
your_project_name, your_framework, your_terminology,
"""
```

### Model, Device and Compute Type

Whisper runs in `dictate-server.py`, not in the daemon. Its defaults are
`medium.en` with the device and compute type auto-detected (`int8_float16` on
CUDA, `int8` on CPU). To change them, set `DEFAULT_MODEL` in
`dictate-server.py`, or pass `--model`, `--device` or `--compute-type` through
`SERVER_ARGS` in `install.sh`, then rerun `./install.sh`.

### Use a GPU on Another Machine

Every machine runs the Whisper server: `install.sh` installs it as the
socket-activated user service `dictation-server` (systemd listens on
127.0.0.1:8765 and starts it on the first request). A machine without a GPU
can also use a GPU machine's server (Study25 here), and route `--backend local`
rewrites to that machine's Ollama. The daemon opens an SSH tunnel when a
recording starts and uses it only if it comes up in time; otherwise this
machine's server transcribes. Anthropic rewrites never go through the tunnel.

On the client, set `REMOTE_SSH_HOSTS` and `REMOTE_SERVER_HOSTNAME` at the top
of `dictate-daemon.py` (or `DICTATION_REMOTE_HOSTS=host1,host2`), and
`DICTATION_REMOTE=0` to turn it off. `./start-dictation-daemon.sh status` shows
whether the remote is up. Design and measurements: `dev-notes/remote-gpu.md`.

## How It Works

### Architecture

```
[Keyboard Shortcut] → [start-dictation-daemon.sh toggle]
                              ↓
                    [dictate-daemon.py]
                              ↓
              ┌───────────────┴───────────────┐
              ↓                               ↓
        [Recording]                    [Transcription]
     (sounddevice)          (dictate-server.py: Study25's
              ↓              via SSH, else this machine's)
        [Audio file]                          ↓
                                      [Apply replacements]
                                              ↓
                                      [Type with xdotool]
```

### Daemon Mode

The daemon (`dictate-daemon.py`) runs as a background process:

- Listens on Unix socket `/tmp/whisper-dictation/daemon.sock`
- Sends recordings to a Whisper server (`dictate-server.py`) rather than loading a model itself
- Responds to toggle/start/stop/status commands

### Autostart

A `.desktop` file is installed to `~/.config/autostart/`:

- Daemon starts automatically on GNOME login
- The Whisper server is a systemd user service: started at login on a GPU
  machine, and on the first request elsewhere

To disable autostart:
```bash
rm ~/.config/autostart/dictate-daemon-start.desktop
```

## File Structure

```
dictation/
├── install.sh                   # Full auto-install script
├── setup-shortcut.sh            # GNOME keyboard/autostart setup
├── dictate-daemon.py            # Main daemon (records, sends to a server, types)
├── dictate-server.py            # Whisper server (every machine runs one)
├── whisper_core.py              # Model loading and protocol for the server
├── whisper_client.py            # Server clients: local, and remote over SSH
├── start-dictation-server.sh    # Wrapper for the server (CUDA library path)
├── systemd/                     # Socket and service units for the server
├── dev-notes/                   # Design notes and tuning logs
├── replacements.txt             # Post-transcription fixes (hot-reloaded)
├── tests/                       # Unit tests (venv/bin/pytest)
├── TODO.md                      # Planned features
├── dictate-toggle.py            # Standalone toggle (slower, loads model each time)
├── dictate-ptt.py               # Push-to-talk mode using pynput
├── dictate-evdev.py             # Push-to-talk mode using evdev
├── start-dictation-daemon.sh    # Wrapper script for daemon mode
├── start-dictation-toggle.sh    # Wrapper for standalone mode
├── start-dictation.sh           # Wrapper for ptt mode
├── start-dictation-evdev.sh     # Wrapper for evdev mode
├── dictate-toggle.desktop       # Desktop launcher for toggle
├── dictate-daemon-start.desktop # Desktop launcher to start daemon
└── venv/                        # Python virtual environment (created by install)
```

## Troubleshooting

### No audio captured

The daemon warns mid-recording if the mic delivers no audio for 3 seconds, or
only digital silence (typical of a muted input). The notification names the
input device in use.

```bash
# Test microphone
arecord -d 3 test.wav && aplay test.wav

# List input devices and see which one the daemon will use
./start-dictation-daemon.sh devices
```

### Daemon not responding
```bash
# Check logs
tail -f /tmp/whisper-dictation/daemon.log

# Kill and restart
pkill -f dictate-daemon
./start-dictation-daemon.sh start
```

### GPU/CUDA errors
```bash
# Check NVIDIA driver
nvidia-smi

# Verify cuDNN installed
pip show nvidia-cudnn-cu12

# Fall back to CPU (edit dictate-daemon.py)
DEVICE = "cpu"
COMPUTE_TYPE = "int8"
```

### Shortcut not working
- Check Settings → Keyboard → Custom Shortcuts
- Look for "Dictate Toggle"
- Verify no conflicts with existing shortcuts

### Text not typing
```bash
# Test xdotool
xdotool type "hello world"

# For Wayland, you may need wtype instead
sudo apt install wtype
```

## Logs

All logs are written to `/tmp/whisper-dictation/daemon.log`:
```bash
tail -f /tmp/whisper-dictation/daemon.log
```

Example output:
```
[22:55:40.838] Command: toggle
[22:55:40.851] Captured 49.8s of audio
[22:55:41.167] Transcribed in 0.30s: git commit --message "fix bug"
[22:55:41.259] Typed: git commit --message "fix bug"...
```

## License

See [LICENSE](LICENSE) file.

## Development

```bash
venv/bin/pip install -r requirements-dev.txt
venv/bin/pytest
```

The tests need no microphone, GPU or running daemon: audio devices, the
Whisper model and typing are faked, and every runtime path is redirected to
a temporary directory.
