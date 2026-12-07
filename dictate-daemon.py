#!/usr/bin/env python3
"""
Whisper dictation daemon - keeps model loaded for fast transcription.
Listens on a Unix socket for record/stop commands.

Usage:
    1. Start daemon: ./dictate-daemon.py start
    2. Toggle recording: ./dictate-daemon.py toggle
    3. Stop daemon: ./dictate-daemon.py stop
"""

import os
import re
import shlex
import sys
import socket
import signal
import subprocess
import tempfile
import time
import unicodedata
import json
import threading
from queue import Queue, Empty
from pathlib import Path
from datetime import datetime

# Run directly (./dictate-daemon.py history) the shebang picks the system
# python3, which lacks the venv's packages. Re-exec under the venv's python.
_VENV_DIR = Path(__file__).resolve().parent / "venv"
if (__name__ == "__main__" and (_VENV_DIR / "bin" / "python3").exists()
        and Path(sys.prefix).resolve() != _VENV_DIR.resolve()):
    os.execv(str(_VENV_DIR / "bin" / "python3"),
             [str(_VENV_DIR / "bin" / "python3"), __file__, *sys.argv[1:]])

import numpy as np
import sounddevice as sd
import soundfile as sf

# Sibling modules. The tests load this file by path, so the repo directory is
# not necessarily on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from whisper_client import LocalServer, RemoteBackend, RemoteNotReady, ServerUnavailable  # noqa: E402

# Configuration
SAMPLE_RATE = 16000
CHANNELS = 1

# Whisper runs in dictate-server.py, never in this daemon. Every machine runs
# one (install.sh sets it up as a socket-activated user service), and the
# model, device and compute type are its settings (--model, --device,
# --compute-type; see dictate-server.py and install.sh).
LOCAL_SERVER_PORT = 8765

# Remote transcription and rewriting on a GPU machine (dev-notes/remote-gpu.md).
# When a recording starts, the daemon opens an SSH tunnel to the first reachable
# host below and sends the audio to dictate-server.py there; `--backend local`
# rewrites go to that machine's Ollama. Whenever the tunnel isn't up in time,
# this machine's own server (LOCAL_SERVER_PORT) is used instead.
#   DICTATION_REMOTE=0              disables remote use on this machine
#   DICTATION_REMOTE_HOSTS=a,b      overrides REMOTE_SSH_HOSTS (ssh config names)
REMOTE_ENABLED = True
REMOTE_SSH_HOSTS = ["Study25ext", "Study25"]  # internet first: a LAN name lookup away from home takes ~4s to fail
REMOTE_SERVER_HOSTNAME = "Study25"   # the server's own machine never tunnels to itself
REMOTE_WHISPER_PORT = 18765          # local end of the tunnel to the server's port 8765
REMOTE_OLLAMA_PORT = 21434           # local end of the tunnel to the server's Ollama (11434)
REMOTE_BATCH_WAIT_S = 1.5            # batch: wait this long for a still-connecting tunnel
REMOTE_STREAMING_WAIT_S = 0.0        # streaming: never delay a phrase for the tunnel

# Audio input device:
#   None   - system default input
#   int    - PortAudio device index (shifts when USB devices are replugged)
#   str    - case-insensitive substring of the device name, e.g. "C930e"; an
#            exact name wins over a substring, and an ambiguous substring is
#            reported rather than guessed
# The DICTATION_AUDIO_DEVICE environment variable overrides this per machine.
# List devices with: ./dictate-daemon.py devices
# If the configured device is missing, the daemon records from the system
# default and says so in a notification.
AUDIO_DEVICE = None

# Streaming mode settings
SILENCE_THRESHOLD = 0.01  # RMS speech gate, used only if the Silero VAD fails to load
SILENCE_DURATION = 0.7    # Seconds of silence to trigger phrase transcription
MIN_PHRASE_DURATION = 0.3 # Minimum audio duration to transcribe

# Streaming phrase detection uses Silero VAD (bundled with faster-whisper) on
# 32ms frames. Unlike a fixed RMS gate it is largely level-independent: on a
# real recording scaled to a quiet mic's level (peak 0.038), RMS > 0.01 found
# 2% of frames as speech vs. 69% at normal level, while Silero still found 53%.
STREAM_VAD_START = 0.4          # speech probability that can open a phrase
STREAM_VAD_HOLD = 0.25          # inside a phrase, frames at/above this stay "speech"
STREAM_START_SECONDS = 0.09     # consecutive speech needed to open a phrase (rejects clicks)
STREAM_PREROLL_SECONDS = 0.2    # audio kept before the opening frame (quiet word onsets)
STREAM_MIN_SPEECH_SECONDS = 0.15  # phrases with less speech than this are dropped

# Mic health. A muted or dead input otherwise looks exactly like "no speech".
MIC_STALL_SECONDS = 3.0       # warn if no audio callbacks arrive for this long
DEAD_MIC_PEAK = 1e-4          # peak below this is digital silence (muted / wrong input)
DEAD_MIC_CHECK_SECONDS = 3.0  # how long of digital silence before warning mid-recording

# Silence inserted where a paused recording resumes, so Whisper hears a gap
# between sentences rather than two voices spliced mid-breath.
PAUSE_JOIN_SECONDS = 0.5

# Dictation history: every recording is appended to history.jsonl (text, timing,
# warnings), and its raw audio is kept as FLAC for HISTORY_AUDIO_DAYS so a lost
# or mis-pasted dictation can be recovered (`history`, `repaste`) or re-tested.
HISTORY_ENABLED = True
HISTORY_DIR = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") / "whisper-dictation"
HISTORY_AUDIO_DAYS = 7  # 0 = don't keep audio

# Mic gain normalization. Quiet mics (peak < NORMALIZE_THRESHOLD) have their
# speech RMS fall below SILENCE_THRESHOLD, which makes compress_silence treat
# an entire recording as dead air and collapse it. Normalize before processing
# when the peak is below this fraction of full scale.
NORMALIZE_THRESHOLD = 0.3  # apply gain if peak amplitude is below this
NORMALIZE_TARGET = 0.7     # scale peak up to this value

# Long-pause compression (batch mode). Normal speech pauses (the natural rhythm
# between phrases and sentences) are left COMPLETELY untouched — re-timing them
# degrades transcription, since Whisper relies on natural cadence and a loudness
# threshold clips the quiet edges of real words. Only genuinely long dead-air
# gaps (you stepped away, stopped to read something) are collapsed, because
# Whisper can hallucinate text over long stretches of silence. We cut only from
# the MIDDLE of such a gap, keeping a generous margin of real silence on each
# side, so no word edge is ever touched and no click is introduced.
LONG_PAUSE_TRIGGER = 8.0  # only compress silence runs LONGER than this (seconds)
LONG_PAUSE_KEEP = 2.0     # collapse such runs down to this many seconds

# Adaptive silence cutoff for batch compression. A FIXED RMS cutoff mis-fires on
# quiet mics: even after normalization, the quiet onset/tail of a real word can
# dip below the cutoff, so those windows get absorbed into an adjacent silence
# run. That over-extends the run past LONG_PAUSE_TRIGGER and lets the middle cut
# clip real speech (observed: "Roth conversions. You can determine" → "Rothcon.
# The"). Instead, derive the cutoff from each recording's OWN speech level —
# SILENCE_REL_FRACTION of a high RMS percentile — so it scales with mic gain.
# Clamp it so it never rises above the old fixed value (never MORE aggressive than
# before) and never falls below a small floor (so a near-silent clip, where the
# percentile lands in noise, still has its genuine dead air collapsed).
SILENCE_REL_PERCENTILE = 95     # percentile of window RMS taken as the speech level
SILENCE_REL_FRACTION = 0.08     # silence cutoff = this fraction of that speech level
SILENCE_THRESHOLD_FLOOR = 0.0025  # cutoff is never clamped below this
PAUSE_PUNCTUATION_THRESHOLD = 1.5  # Silence longer than this = intentional pause, strip punctuation

# Batch-mode VAD. Whisper decodes in 30s windows and can truncate a window early,
# emitting a closing timestamp at the window edge; faster-whisper then treats the
# window as fully consumed and seeks past the untranscribed remainder, silently
# dropping seconds of real speech (see "Window-end truncation" in CLAUDE.md).
# Feeding it VAD-trimmed speech keeps that from happening. These settings are
# deliberately LESS aggressive than faster-whisper's defaults (threshold 0.5,
# pad 400ms) so a quiet or breathy word is never mistaken for silence.
VAD_THRESHOLD = 0.3          # speech probability above this counts as speech
VAD_SPEECH_PAD_MS = 600      # keep this much audio either side of each speech run
VAD_MIN_SILENCE_MS = 2000    # only break a speech run after this much silence

# Trailing silence appended before transcription. It must exceed
# VAD_MIN_SILENCE_MS + VAD_SPEECH_PAD_MS so VAD always closes the final speech
# run. If the user stops recording right after their last word, a shorter pad
# leaves that run open to the very end of the clip, and Whisper then ends the
# segment early and stretches its last word over the final phrase, dropping it
# (see "Trailing pad" in CLAUDE.md).
TAIL_PAD_SECONDS = (VAD_MIN_SILENCE_MS + VAD_SPEECH_PAD_MS) / 1000 + 0.5

# Truncation fingerprint. A window-end truncation leaves the last decoded word
# stretched across the skipped audio, so an implausibly long word duration is a
# reliable signal that speech was dropped. Log it rather than fail silently.
LONG_WORD_WARN = 3.0  # seconds; no real single word lasts this long

# Whisper prompt. Deliberately domain-neutral so journaling, personal talk and
# non-Linux technical work are not biased toward developer vocabulary; terms you
# say often go in replacements.txt. Keep it a plain sentence: a bare keyword list
# made medium.en skip ~35s of ordinary speech in one recording (see "Initial
# prompt" in CLAUDE.md).
INITIAL_PROMPT = (
    "Hello. This is a transcript of a person speaking in full sentences, "
    "with proper punctuation and capitalization."
)

# A gap this long between decoded segments cannot be real silence: dead air over
# LONG_PAUSE_TRIGGER is collapsed before transcription. It means speech was skipped.
SEGMENT_GAP_WARN = 10.0

# Post-transcription replacements live in replacements.txt next to this script
# (format and matching rules are documented at the top of that file). The file is
# re-read whenever it changes, so adding a replacement needs no daemon restart.
SCRIPT_DIR = Path(__file__).resolve().parent
REPLACEMENTS_FILE = SCRIPT_DIR / "replacements.txt"

# Post-processing for batch transcription. Empty list = raw (no rewrite).
# The value is an argv list passed to subprocess; the first token must be on
# POST_CMD_SAFELIST to prevent the IPC channel from becoming a generic exec.
DEFAULT_BATCH_POST_CMD: list = []

POST_CMD_SAFELIST = {"text-clean", "bulletize"}

POST_TIMEOUT_SEC = 120  # fall back to raw if wrapper exceeds this


def _read_claude_api_env() -> tuple[dict, str]:
    """Read API env vars and node bin dir from ~/.claude/settings.json.

    Returns (env_dict, node_bin_dir). Both may be empty/empty-string if the
    file is absent or malformed.
    """
    settings_path = Path.home() / ".claude" / "settings.json"
    try:
        with open(settings_path) as f:
            settings = json.load(f)
    except (OSError, ValueError):
        return {}, ""

    env = {k: v for k, v in settings.get("env", {}).items() if isinstance(v, str)}

    node_bin_dir = ""
    helper = settings.get("apiKeyHelper", "")
    if helper:
        try:
            node_exe = shlex.split(helper)[0]
            node_bin_dir = str(Path(node_exe).parent)
        except (ValueError, IndexError):
            pass

    return env, node_bin_dir


# Common Whisper hallucinations (typically appear at end of transcription)
# These are artifacts from YouTube training data
# Common Whisper hallucination patterns (typically at end of transcription).
# These are regex patterns matched case-insensitively against the end of the text.
# Each pattern can optionally match trailing filler like ", and have a great day."
_HALLUCINATION_TAIL = r"(?:[,.!]?\s*and\s+.{0,40})?[.!]?"
HALLUCINATION_PATTERNS = [
    r"thanks?\s+(?:you\s+)?(?:so much\s+)?for\s+watching" + _HALLUCINATION_TAIL,
    r"thanks?\s+(?:you\s+)?(?:so much\s+)?for\s+(?:reading|viewing)" + _HALLUCINATION_TAIL,
    r"thanks?\s+(?:you\s+)?(?:so much\s+)?for\s+listening" + _HALLUCINATION_TAIL,
    r"(?:please\s+)?(?:don'?t\s+forget\s+to\s+)?(?:like\s+and\s+)?subscribe" + _HALLUCINATION_TAIL,
    r"see\s+you(?:\s+\w+){0,2}\s+(?:in\s+the\s+)?next\s+(?:video|time|one)" + _HALLUCINATION_TAIL,
    r"\bbye[\s-]*bye" + _HALLUCINATION_TAIL,
    r"\bbye[.!]?",
    r"thank\s+you\s+for\s+(?:your\s+)?\w+(?:\s+\w+){0,1}" + r"[.!]?",
    r"thank\s+you\s+very\s+much" + _HALLUCINATION_TAIL,
    r"thank\s+you" + _HALLUCINATION_TAIL,
    r"and\s+that'?s\s+it" + _HALLUCINATION_TAIL,
    r"that'?s\s+it" + _HALLUCINATION_TAIL,
    r"that'?s\s+all\s+for\s+(?:today|now)" + _HALLUCINATION_TAIL,
    r"that'?s\s+all" + _HALLUCINATION_TAIL,
    r"i'?ll\s+see\s+you(?:\s+\w+){0,2}\s+(?:in\s+the\s+)?next\s+(?:video|one)" + _HALLUCINATION_TAIL,
    r"have\s+a\s+(?:great|good|nice|wonderful)\s+(?:day|one)" + _HALLUCINATION_TAIL,
    r"(?:in\s+the\s+)?description\s+(?:of\s+this\s+|below\s+)?video" + _HALLUCINATION_TAIL,
    r"(?:check\s+(?:out\s+)?)?(?:the\s+)?links?\s+in\s+the\s+description" + _HALLUCINATION_TAIL,
]
_HALLUCINATION_RE = [re.compile(p + r"[\s.]*$", re.IGNORECASE) for p in HALLUCINATION_PATTERNS]

# Paths
STATE_DIR = Path("/tmp/whisper-dictation")
SOCKET_PATH = STATE_DIR / "daemon.sock"
PID_FILE = STATE_DIR / "daemon.pid"
LOG_FILE = STATE_DIR / "daemon.log"
AUDIO_FILE = STATE_DIR / "recording.wav"
LAST_AUDIO_FILE = STATE_DIR / "last-recording.wav"        # compressed+padded audio sent to Whisper
LAST_RAW_AUDIO_FILE = STATE_DIR / "last-recording-raw.wav"  # original uncompressed audio (for debugging)
POST_CMD_FILE = STATE_DIR / "batch-post-cmd"
STAGE_FILE = STATE_DIR / "post-stage1.txt"  # bulletize's text-clean output


def normalize_whitespace(text: str) -> str:
    """Collapse multiple spaces into single spaces."""
    return re.sub(r' {2,}', ' ', text)


# ydotool's `type` looks each character up in a 128-entry keycode table indexed
# by a *signed* char, so any byte >= 0x80 indexes before the array and emits
# arbitrary keystrokes. Fold to ASCII first. This applies only to the ydotool
# path — clipboard and emacsclient inserts handle UTF-8 fine and keep the
# typographic punctuation that text-clean produces.
ASCII_PUNCT_MAP = {
    '‘': "'", '’': "'", '‚': "'", '‛': "'",
    '“': '"', '”': '"', '„': '"', '‟': '"',
    '′': "'", '″': '"',
    '‐': '-', '‑': '-', '‒': '-', '–': '-',
    '—': '-', '―': '-', '−': '-',
    '…': '...', '•': '*', ' ': ' ', '⁄': '/',
}
_ASCII_PUNCT_TABLE = str.maketrans(ASCII_PUNCT_MAP)


def to_ascii(text: str) -> str:
    """Fold text to pure ASCII so ydotool cannot emit out-of-range keycodes."""
    text = text.translate(_ASCII_PUNCT_TABLE)
    if text.isascii():
        return text
    # Strip accents (é -> e), then replace anything still outside ASCII so a
    # dropped character is visible rather than silently corrupting keystrokes.
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = ''.join(c for c in decomposed if not unicodedata.combining(c))
    return ''.join(c if c.isascii() else '?' for c in stripped)


NSP_TRAILING_THRESHOLD = 0.80  # drop trailing segments with no_speech_prob >= this
NSP_MAX_DROP_DURATION = 2.0   # never drop segments longer than this (real speech, not filler)

def normalize_audio(audio: np.ndarray) -> tuple:
    """Apply gain if the recording is too quiet for silence detection to work.

    Returns (normalized_audio, gain_applied). gain_applied is 1.0 when no
    adjustment was made.
    """
    peak = float(np.max(np.abs(audio)))
    if peak < NORMALIZE_THRESHOLD and peak > 0:
        gain = NORMALIZE_TARGET / peak
        return (audio * gain).astype(audio.dtype), gain
    return audio, 1.0


def compress_silence(audio: np.ndarray) -> tuple:
    """Collapse only genuinely long dead-air gaps; leave normal speech untouched.

    A silence run is compressed only if it is longer than LONG_PAUSE_TRIGGER
    (i.e. you stepped away or stopped to read), in which case it is shortened to
    LONG_PAUSE_KEEP seconds.  Every shorter pause — the natural rhythm between
    phrases and sentences — is passed through verbatim, because re-timing normal
    speech degrades transcription (Whisper relies on natural cadence, and the
    RMS threshold clips the quiet edges of real words).

    When a long gap is collapsed we keep half of LONG_PAUSE_KEEP at each end and
    drop only the middle.  The kept margins (~1s each side) far exceed any word's
    quiet onset/offset, so no speech edge is ever touched and the cut sits in
    truly silent audio (no click).

    The silence cutoff is adaptive: derived from this recording's own speech level
    (see SILENCE_REL_* constants) rather than a fixed RMS value, so quiet-mic word
    edges aren't misclassified as silence and absorbed into a run.

    Returns (compressed_audio, seconds_removed, compression_events, cutoff) where
    each event is {raw_start, raw_end, comp_pos, removed} (seconds): raw_start/
    raw_end bracket the gap in the original audio, comp_pos is where the shortened
    gap begins in the compressed audio, and removed is how much silence was
    dropped. cutoff is the adaptive RMS threshold used (for logging/diagnostics).
    """
    window = int(0.02 * SAMPLE_RATE)  # 20ms analysis windows
    trigger = int(LONG_PAUSE_TRIGGER * SAMPLE_RATE)
    keep = int(LONG_PAUSE_KEEP * SAMPLE_RATE)
    n_windows = len(audio) // window
    if n_windows == 0:
        return audio, 0.0, [], SILENCE_THRESHOLD

    rms = np.array([
        np.sqrt(np.mean(audio[i * window:(i + 1) * window] ** 2))
        for i in range(n_windows)
    ])
    # Adaptive cutoff: a small fraction of the recording's speech level, clamped
    # so it is never more aggressive than the old fixed cutoff and never collapses
    # below a floor (which would let mic noise read as speech in a silent clip).
    speech_level = float(np.percentile(rms, SILENCE_REL_PERCENTILE))
    cutoff = float(np.clip(
        speech_level * SILENCE_REL_FRACTION,
        SILENCE_THRESHOLD_FLOOR,
        SILENCE_THRESHOLD,
    ))
    is_silent = rms < cutoff

    kept = []
    compression_events = []
    output_samples = 0
    i = 0
    while i < n_windows:
        if is_silent[i]:
            j = i
            while j < n_windows and is_silent[j]:
                j += 1
            silent_samples = (j - i) * window
            run_start = i * window
            run_end = j * window
            if silent_samples > trigger:
                # Long dead-air gap: keep keep/2 at each end, drop the middle.
                head = keep // 2
                tail = keep - head
                chunk = np.concatenate([
                    audio[run_start: run_start + head],
                    audio[run_end - tail: run_end],
                ])
                compression_events.append({
                    "raw_start": run_start / SAMPLE_RATE,
                    "raw_end": run_end / SAMPLE_RATE,
                    "comp_pos": output_samples / SAMPLE_RATE,
                    "removed": (silent_samples - keep) / SAMPLE_RATE,
                })
            else:
                # Normal pause — pass through untouched.
                chunk = audio[run_start: run_end]
            kept.append(chunk)
            output_samples += len(chunk)
            i = j
        else:
            chunk = audio[i * window: (i + 1) * window]
            kept.append(chunk)
            output_samples += len(chunk)
            i += 1

    remainder = audio[n_windows * window:]
    if len(remainder) > 0:
        kept.append(remainder)

    compressed = np.concatenate(kept) if kept else audio.copy()
    removed = (len(audio) - len(compressed)) / SAMPLE_RATE
    return compressed, removed, compression_events, cutoff


def drop_trailing_high_nsp(segments: list) -> list:
    """Drop trailing segments with high no_speech_prob (Whisper hallucinations).

    When speech ends and there is trailing silence or noise, Whisper often
    emits short filler segments like 'Thanks.' or 'All right.' with elevated
    no_speech_prob values.  Strip them from the tail, but keep at least one
    segment so we never discard a single-segment transcription.

    Only drop segments that are short — long segments are real speech even if
    Whisper assigns a high no_speech_prob.
    """
    cut = len(segments)
    while cut > 1:
        seg = segments[cut - 1]
        nsp = getattr(seg, 'no_speech_prob', 0.0)
        duration = seg.end - seg.start
        if nsp >= NSP_TRAILING_THRESHOLD and duration <= NSP_MAX_DROP_DURATION:
            # If the preceding segment ends mid-sentence, this segment likely
            # completes it — preserve it regardless of nsp.
            prev_text = segments[cut - 2].text.strip()
            if prev_text and prev_text[-1] not in '.!?':
                break
            cut -= 1
        else:
            break
    if cut < len(segments):
        dropped = " ".join(s.text.strip() for s in segments[cut:])
        log(f"Dropped {len(segments) - cut} trailing high-nsp segment(s): '{dropped}'")
        return segments[:cut]
    return segments


def drop_trailing_echo(segments: list) -> list:
    """Drop the final segment if it's a fuzzy echo of the previous segment's tail.

    Whisper sometimes hallucinates a short trailing segment that echoes the
    end of the main transcription with slight word variations (e.g., "4th"
    becomes "3rd").  These are too different for exact overlap removal but
    are clearly not real speech.

    Heuristic: if the last segment is short (< 3s) and > 60% of its unique
    words appear in the last 12 words of the previous segment, drop it.
    """
    if len(segments) < 2:
        return segments
    last = segments[-1]
    prev = segments[-2]
    # Only consider short trailing segments
    if (last.end - last.start) > 3.0:
        return segments
    def norm_words(text):
        return [re.sub(r'[^\w]', '', w.lower()) for w in text.split() if re.sub(r'[^\w]', '', w.lower())]
    last_words = set(norm_words(last.text))
    prev_tail = set(norm_words(prev.text)[-12:])
    if not last_words:
        return segments
    overlap_ratio = len(last_words & prev_tail) / len(last_words)
    if overlap_ratio >= 0.6:
        log(f"Dropped trailing echo segment ({overlap_ratio:.0%} word overlap): '{last.text.strip()}'")
        return segments[:-1]
    return segments


def remove_segment_overlaps(seg_texts: list) -> list:
    """Remove content repeated across adjacent segment boundaries.

    Whisper sometimes ends a segment mid-phrase and repeats the tail words at
    the start of the next segment.  For each consecutive pair we find the
    longest suffix of seg[i] (up to 30 words) that matches the prefix of
    seg[i+1] and strip that prefix.

    Also handles the case where an entire segment is a duplicate of content
    already present in the previous segment (Whisper occasionally re-emits a
    full sentence when the audio has trailing silence).
    """
    def norm_words(text):
        """Return list of (normalized, original_token) for each word."""
        result = []
        for tok in text.split():
            w = re.sub(r'[^\w]', '', tok.lower())
            if w:
                result.append((w, tok))
        return result

    result = list(seg_texts)
    for i in range(len(result) - 1):
        prev = norm_words(result[i])
        nxt  = norm_words(result[i + 1])
        if not prev or not nxt:
            continue

        # Check if nxt is entirely contained at the end of prev (full duplicate).
        nxt_words = [w for w, _ in nxt]
        prev_words = [w for w, _ in prev]
        if nxt_words == prev_words[-len(nxt_words):]:
            log(f"Removed duplicate segment ({len(nxt_words)} words): '{result[i + 1].strip()}'")
            result[i + 1] = ''
            continue

        max_check = min(len(prev), len(nxt), 30)
        overlap = 0
        for k in range(max_check, 2, -1):
            if [w for w, _ in prev[-k:]] == [w for w, _ in nxt[:k]]:
                overlap = k
                break
        if overlap:
            # Skip the first `overlap` word-tokens in result[i+1]
            tokens = result[i + 1].split()
            consumed, skip = 0, 0
            for tok in tokens:
                skip += 1
                if re.sub(r'[^\w]', '', tok.lower()):
                    consumed += 1
                if consumed >= overlap:
                    break
            trimmed = ' '.join(tokens[skip:]).lstrip(' ,.')
            log(f"Removed cross-segment overlap ({overlap} words): dropped '{' '.join(tokens[:skip])}'")
            result[i + 1] = trimmed
    return result


def _unquote_rule_side(side: str) -> str:
    side = side.strip()
    if len(side) >= 2 and side[0] == '"' and side[-1] == '"':
        return side[1:-1]
    return side


def parse_replacements(text: str) -> list:
    """Parse replacements.txt content into an ordered list of (wrong, correct).

    Raises ValueError naming the offending line, so a typo is reported rather
    than silently dropping a rule.
    """
    rules = []
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "=>" not in stripped:
            raise ValueError(f"line {lineno}: expected 'wrong => correct': {stripped!r}")
        wrong, correct = stripped.split("=>", 1)
        wrong, correct = _unquote_rule_side(wrong), _unquote_rule_side(correct)
        if not wrong:
            raise ValueError(f"line {lineno}: empty left-hand side: {stripped!r}")
        rules.append((wrong, correct))
    return rules


def _replacement_anchor(ch: str, side: str) -> str:
    """Boundary anchor for one edge of a key (see the header of replacements.txt)."""
    if ch == '' or ch.isspace():
        return ''
    if ch.isalnum() or ch == '_':
        return r'\b'
    return r'(?<!\S)' if side == 'L' else r'(?!\S)'


def compile_replacements(rules: list) -> list:
    """[(wrong, correct)] -> [(compiled pattern, correct)]."""
    compiled = []
    for wrong, correct in rules:
        pattern = (_replacement_anchor(wrong[:1], 'L') + re.escape(wrong)
                   + _replacement_anchor(wrong[-1:], 'R'))
        compiled.append((re.compile(pattern, re.IGNORECASE), correct))
    return compiled


class ReplacementRules:
    """replacements.txt, re-read whenever its mtime changes.

    A file that is missing or fails to parse keeps the previous rules in
    effect and logs the reason once per change, so a half-saved edit never
    wipes out every replacement mid-dictation.
    """

    def __init__(self, path: Path):
        self.path = path
        self._mtime = None
        self._compiled: list = []
        self._lock = threading.Lock()

    def get(self) -> list:
        with self._lock:
            try:
                mtime = self.path.stat().st_mtime_ns
            except OSError as e:
                if self._mtime != "missing":
                    log(f"Replacements file unavailable ({e}); keeping {len(self._compiled)} rule(s)")
                    self._mtime = "missing"
                return self._compiled
            if mtime != self._mtime:
                self._mtime = mtime
                try:
                    rules = parse_replacements(self.path.read_text())
                    self._compiled = compile_replacements(rules)
                    log(f"Loaded {len(rules)} replacement(s) from {self.path}")
                except (OSError, ValueError, re.error) as e:
                    log(f"Replacements file {self.path} not loaded ({e}); "
                        f"keeping previous {len(self._compiled)} rule(s)")
            return self._compiled


_replacement_rules = ReplacementRules(REPLACEMENTS_FILE)


def apply_replacements(text: str, compiled: list | None = None) -> str:
    """Apply post-processing replacements to fix common transcription errors.

    `compiled` defaults to the rules in replacements.txt (see ReplacementRules).
    """
    if compiled is None:
        compiled = _replacement_rules.get()
    for pattern, correct in compiled:
        # A function replacement keeps `correct` literal (no \\1 or \\g<> parsing).
        text = pattern.sub(lambda _m, c=correct: c, text)
    return text


def strip_hallucinations(text: str) -> str:
    """Remove common Whisper hallucinations from the end of transcriptions."""
    original = text
    changed = True
    while changed:
        changed = False
        for pattern in _HALLUCINATION_RE:
            m = pattern.search(text)
            if m:
                text = text[:m.start()].rstrip()
                changed = True
    # Strip trailing conjunctions/connectors left dangling after hallucination removal
    text = re.sub(r'\s+(?:and|so|but|or|now|well)\s*$', '', text, flags=re.IGNORECASE)
    if text != original:
        log(f"Stripped hallucination: '{original[len(text):].strip()}'")
    return text


def strip_trailing_ellipsis(text: str) -> str:
    """Strip trailing ellipsis that Whisper adds for incomplete sentences.

    Whisper adds '...' when it detects speech was cut off mid-sentence, or
    hallucinates repeated '...' patterns during trailing silence.
    Always called after transcription regardless of mode.
    """
    import re
    # Strip any number of trailing ellipsis patterns (ASCII or Unicode), space-separated or not
    text = re.sub(r'(\s*(\.\.\.|\.\.|…))+\s*$', '', text)
    return text


def strip_trailing_punctuation(text: str) -> str:
    """Strip trailing sentence-ending punctuation for streaming mode.

    This prevents periods from being inserted when pausing mid-dictation.
    Keeps commas and other mid-sentence punctuation.
    Note: Ellipsis is handled separately by strip_trailing_ellipsis().
    """
    # Strip trailing whitespace first
    text = text.rstrip()
    # Remove sentence-ending punctuation
    while text and text[-1] in '.!?':
        text = text[:-1]
    return text


def log(message: str):
    """Log with timestamp."""
    timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    log_line = f"[{timestamp}] {message}"
    # When running as daemon, stdout is redirected to LOG_FILE, so just print.
    # Only write directly to file when stdout is NOT already the log file
    # (i.e., when running in foreground for debugging).
    print(log_line, flush=True)
    # Check if stdout is redirected to the log file (daemon mode)
    try:
        if not hasattr(sys.stdout, 'name') or sys.stdout.name != str(LOG_FILE):
            with open(LOG_FILE, "a") as f:
                f.write(log_line + "\n")
    except Exception:
        pass


def notify(message: str, urgency: str = "normal"):
    """Show desktop notification."""
    try:
        subprocess.Popen(
            ["notify-send", "-u", urgency, "-t", "2000", "Dictation", message],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
    except Exception:
        pass


# Variables that tie a process to the graphical session. A daemon started over
# SSH has none of the display ones and XDG_SESSION_TYPE=tty, so every xdotool,
# xclip and wl-copy call fails. These are copied from the systemd user manager,
# where GNOME (and most other desktops) import them at login.
GRAPHICAL_ENV_VARS = (
    "DISPLAY", "XAUTHORITY", "WAYLAND_DISPLAY",
    "XDG_SESSION_TYPE", "XDG_CURRENT_DESKTOP",
)


def has_graphical_env(env=None) -> bool:
    """True if env names a display that typing and pasting can reach."""
    env = os.environ if env is None else env
    session_type = env.get("XDG_SESSION_TYPE", "").lower()
    if session_type == "wayland":
        return bool(env.get("WAYLAND_DISPLAY"))
    if session_type == "x11":
        return bool(env.get("DISPLAY"))
    return False


def _systemd_user_env() -> dict:
    """The systemd user manager's environment, or {} if it can't be read."""
    try:
        out = subprocess.run(
            ["systemctl", "--user", "show-environment"],
            capture_output=True, text=True, timeout=2,
        ).stdout
    except Exception:
        return {}
    env = {}
    for line in out.splitlines():
        key, sep, value = line.partition("=")
        if sep:
            env[key] = value
    return env


def adopt_graphical_env() -> bool:
    """Make sure the daemon can reach the desktop; adopt the session's env if not.

    Returns True when a usable display is set afterwards. Called at startup and
    before every paste, so a daemon started before login recovers once the
    user logs in.
    """
    if has_graphical_env():
        return True
    session = _systemd_user_env()
    if not has_graphical_env(session):
        return False
    adopted = {k: session[k] for k in GRAPHICAL_ENV_VARS if k in session}
    os.environ.update(adopted)
    log("No graphical session in the daemon's environment (started over SSH?); "
        "adopted it from the systemd user manager: "
        + ", ".join(f"{k}={v}" for k, v in adopted.items()))
    return True


NO_DISPLAY_MESSAGE = (
    "no graphical session: DISPLAY and WAYLAND_DISPLAY are unset and the "
    "systemd user manager has none either, so text cannot be typed. "
    "Restart the daemon from the desktop session"
)


def play_sound(sound_name: str):
    """Play a system sound for audio feedback."""
    sound_path = f"/usr/share/sounds/freedesktop/stereo/{sound_name}.oga"
    if not Path(sound_path).exists():
        return

    # Try pw-play (PipeWire), then paplay (PulseAudio), then aplay (ALSA)
    for player in ["pw-play", "paplay", "aplay"]:
        try:
            subprocess.Popen(
                [player, sound_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
            return
        except FileNotFoundError:
            continue


# --- Streaming phrase detection -------------------------------------------

VAD_FRAME_SAMPLES = 512  # Silero's frame at 16 kHz (32 ms)


class StreamingVAD:
    """Silero VAD fed one 512-sample frame at a time.

    faster-whisper's SileroVADModel only scores a whole array at once; this
    runs the same ONNX session per frame, carrying the LSTM state (h, c) and
    the 64-sample context across calls. Scores are identical to the batch
    call on the same audio (tested), and a frame costs ~0.2 ms on CPU, so it
    is cheap enough to run inside the audio callback.
    """

    CONTEXT_SAMPLES = 64

    def __init__(self, model=None):
        if model is None:
            from faster_whisper.vad import get_vad_model
            model = get_vad_model()
        self._session = model.session
        self.reset()

    def reset(self):
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros(self.CONTEXT_SAMPLES, dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        """Speech probability of one VAD_FRAME_SAMPLES-long float32 frame."""
        frame = np.asarray(frame, dtype=np.float32).reshape(-1)
        x = np.concatenate([self._context, frame])[None, :]
        out, self._h, self._c = self._session.run(
            None, {"input": x, "h": self._h, "c": self._c})
        self._context = frame[-self.CONTEXT_SAMPLES:]
        return float(np.squeeze(out))


class Reframer:
    """Re-cut variable-size audio callback blocks into fixed-size frames."""

    def __init__(self, frame_samples: int = VAD_FRAME_SAMPLES):
        self.frame_samples = frame_samples
        self._buf = np.zeros(0, dtype=np.float32)

    def push(self, samples: np.ndarray) -> list:
        self._buf = np.concatenate([self._buf, np.asarray(samples, dtype=np.float32).reshape(-1)])
        n = len(self._buf) // self.frame_samples
        frames = [self._buf[i * self.frame_samples:(i + 1) * self.frame_samples] for i in range(n)]
        self._buf = self._buf[n * self.frame_samples:]
        return frames

    def remainder(self) -> np.ndarray:
        """Samples not yet returned as a frame (cleared)."""
        rest, self._buf = self._buf, np.zeros(0, dtype=np.float32)
        return rest


class PhraseSegmenter:
    """Split a stream of scored frames into phrases for streaming transcription.

    Fed (frame, speech_probability) in order; returns (audio, pause_s) items
    that are ready to transcribe. Time is stream time (frames consumed), not
    wall time, so behavior is deterministic and testable.

    - A phrase OPENS after `start_s` of consecutive frames scoring >= start
      threshold, and includes `preroll_s` of audio before that run so a quiet
      word onset ("s", "f", "h") is not clipped.
    - Inside a phrase, a frame scoring >= hold threshold counts as speech
      (hysteresis: words trail off below the opening threshold).
    - A phrase CLOSES after `silence_s` of non-speech. A closed phrase with less
      than `min_speech_s` of speech is a click or cough and is dropped.
    - A closed phrase waits ("pending") to measure the pause that follows it:
      it is released when speech opens the next phrase, or when the pause
      reaches `max_pause_s`. pause_s counts from the close, i.e. it excludes
      the first `silence_s` (the same meaning as the original wall-clock
      version, so PAUSE_PUNCTUATION_THRESHOLD keeps its meaning).
    """

    def __init__(self, *, frame_samples: int = VAD_FRAME_SAMPLES,
                 sample_rate: int = SAMPLE_RATE,
                 start_threshold: float = STREAM_VAD_START,
                 hold_threshold: float = STREAM_VAD_HOLD,
                 start_s: float = STREAM_START_SECONDS,
                 preroll_s: float = STREAM_PREROLL_SECONDS,
                 silence_s: float = SILENCE_DURATION,
                 min_speech_s: float = STREAM_MIN_SPEECH_SECONDS,
                 max_pause_s: float = PAUSE_PUNCTUATION_THRESHOLD):
        from collections import deque
        self.frame_s = frame_samples / sample_rate
        frames = lambda s: max(1, int(round(s / self.frame_s)))
        self.start_threshold = start_threshold
        self.hold_threshold = hold_threshold
        self._start_frames = frames(start_s)
        self._silence_frames = frames(silence_s)
        self._min_speech_frames = frames(min_speech_s)
        self._max_pause_frames = frames(max_pause_s)
        self._preroll = deque(maxlen=int(round(preroll_s / self.frame_s)) + self._start_frames)
        self._run = 0            # consecutive opening-speech frames while idle
        self._frames: list = []  # open phrase
        self._speech = 0         # speech frames in the open phrase
        self._silence = 0        # trailing non-speech frames in the open phrase
        self._pending = None     # closed phrase audio awaiting its pause measurement
        self._pending_frames = 0

    @property
    def in_phrase(self) -> bool:
        return bool(self._frames)

    def feed(self, frame: np.ndarray, prob: float) -> list:
        out = []
        if self._pending is not None:
            self._pending_frames += 1
        if not self._frames:
            self._preroll.append(frame)
            self._run = self._run + 1 if prob >= self.start_threshold else 0
            if self._run >= self._start_frames:
                if self._pending is not None:
                    out.append(self._release_pending())
                self._frames = list(self._preroll)
                self._preroll.clear()
                self._speech = self._run
                self._silence = 0
                self._run = 0
            elif (self._pending is not None
                  and self._pending_frames >= self._max_pause_frames):
                out.append(self._release_pending())
            return out

        self._frames.append(frame)
        if prob >= self.hold_threshold:
            self._speech += 1
            self._silence = 0
        else:
            self._silence += 1
            if self._silence >= self._silence_frames:
                audio = self._close()
                if audio is not None:
                    self._pending = audio
                    self._pending_frames = 0
        return out

    def flush(self, pause_s: float = 0.0) -> list:
        """Release everything (end of recording / mode switch) with `pause_s`."""
        out = []
        if self._pending is not None:
            audio, _ = self._release_pending()
            out.append((audio, pause_s))
        if self._frames:
            audio = self._close()
            if audio is not None:
                out.append((audio, pause_s))
        self._preroll.clear()
        self._run = 0
        return out

    def _close(self):
        frames, speech = self._frames, self._speech
        self._frames, self._speech, self._silence = [], 0, 0
        if speech < self._min_speech_frames:
            return None
        return np.concatenate(frames)

    def _release_pending(self):
        item = (self._pending, self._pending_frames * self.frame_s)
        self._pending, self._pending_frames = None, 0
        return item


# --- Mic health ------------------------------------------------------------

def mic_problem(elapsed: float, since_audio: float, peak: float, got_audio: bool,
                device_name: str = "") -> str | None:
    """Describe a mic that is not delivering usable audio, or None if it's fine.

    `since_audio` is seconds since the last audio callback (or since the
    recording started, if none has arrived). `peak` is the max |sample| so far.
    """
    dev = f" ({device_name})" if device_name else ""
    if since_audio >= MIC_STALL_SECONDS:
        return f"Mic delivered no audio for {since_audio:.0f}s{dev}"
    if got_audio and elapsed >= DEAD_MIC_CHECK_SECONDS and peak < DEAD_MIC_PEAK:
        return f"Mic is silent (peak {peak:.6f}){dev}: muted or wrong input?"
    return None


# --- Input device selection --------------------------------------------------

class AudioDeviceError(Exception):
    pass


def parse_device_setting(value) -> int | str | None:
    """AUDIO_DEVICE / DICTATION_AUDIO_DEVICE value -> None, index, or name."""
    if value is None:
        return None
    if isinstance(value, int):
        return value
    value = str(value).strip()
    if not value or value.lower() in ("none", "default"):
        return None
    return int(value) if value.isdigit() else value


def resolve_input_device(device, query=None) -> tuple:
    """(index, name) for an input device; index None means the system default.

    `device` is None, an index, or a case-insensitive substring of a device
    name (an exact name wins). `query` defaults to sounddevice.query_devices
    and is injectable for tests. Raises AudioDeviceError naming the inputs.
    """
    query = query or sd.query_devices
    try:
        if device is None:
            return None, str(query(kind="input")["name"])
        if isinstance(device, int):
            info = query(device)
            if int(info.get("max_input_channels", 0)) < 1:
                raise AudioDeviceError(f"device {device} ({info['name']!r}) has no input channels")
            return device, str(info["name"])
        inputs = [(i, str(d["name"])) for i, d in enumerate(query())
                  if int(d.get("max_input_channels", 0)) > 0]
    except AudioDeviceError:
        raise
    except Exception as e:  # PortAudio raises ValueError / PortAudioError
        raise AudioDeviceError(f"no input device {device!r}: {e}") from e
    want = device.lower()
    exact = [(i, n) for i, n in inputs if n.lower() == want]
    if exact:
        return exact[0]
    matches = [(i, n) for i, n in inputs if want in n.lower()]
    if len(matches) == 1:
        return matches[0]
    names = ", ".join(repr(n) for _, n in (matches or inputs))
    if not matches:
        raise AudioDeviceError(f"no input device matches {device!r}; inputs are: {names}")
    raise AudioDeviceError(f"{device!r} matches more than one input device: {names}")


def refresh_audio_devices():
    """Make PortAudio rescan devices (it caches the list from process start).

    Only safe while no stream is open; the daemon calls it between recordings.
    """
    try:
        sd._terminate()
        sd._initialize()
    except Exception as e:
        log(f"PortAudio refresh failed: {e}")


# --- Dictation history ---------------------------------------------------------

class History:
    """Append-only JSONL log of dictations, plus their raw audio for a while."""

    def __init__(self, base_dir: Path, audio_days: float = HISTORY_AUDIO_DAYS):
        self.base_dir = base_dir
        self.file = base_dir / "history.jsonl"
        self.edits_file = base_dir / "edits.jsonl"
        self.audio_dir = base_dir / "audio"
        self.audio_days = audio_days

    def record(self, entry: dict, audio: np.ndarray | None = None,
               now: datetime | None = None) -> dict:
        """Append `entry` (with timestamp, and audio path if kept); return it."""
        now = now or datetime.now()
        entry = {"ts": now.isoformat(timespec="seconds"), **entry}
        self.base_dir.mkdir(parents=True, exist_ok=True)
        if audio is not None and len(audio) and self.audio_days > 0:
            self.audio_dir.mkdir(parents=True, exist_ok=True)
            path = self.audio_dir / f"{now.strftime('%Y%m%d-%H%M%S-%f')}.flac"
            try:
                sf.write(str(path), audio, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
                entry["audio"] = str(path)
            except Exception as e:
                log(f"History audio not saved: {e}")
        with open(self.file, "a") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def recent(self, n: int = 10) -> list:
        """The last `n` entries, oldest first. Unparseable lines are skipped."""
        try:
            lines = self.file.read_text().splitlines()
        except OSError:
            return []
        out = []
        for line in reversed(lines):
            if len(out) >= n:
                break
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return list(reversed(out))

    def nth_text(self, n: int = 1) -> dict | None:
        """The n-th most recent entry that produced text (1 = latest)."""
        with_text = [e for e in self.recent(max(n, 1) + 200) if e.get("text")]
        return with_text[-n] if 0 < n <= len(with_text) else None

    def record_edit(self, edited_text: str, n: int = 1,
                    now: datetime | None = None) -> dict | None:
        """Pair your hand-edited version with the n-th dictation (as numbered by
        `history`) in edits.jsonl. Each line is a self-contained before/after
        sample for tuning post-processing prompts and models. None if no #n."""
        entry = self.nth_text(n)
        if entry is None:
            return None
        now = now or datetime.now()
        sample = {
            "ts": now.isoformat(timespec="seconds"),
            "dictation_ts": entry.get("ts"),
            "post_cmd": entry.get("post_cmd", "raw"),
            "raw_text": entry.get("raw_text", entry["text"]),
            "cleaned_text": entry.get("cleaned_text"),
            "ai_text": entry["text"],
            "edited_text": edited_text,
        }
        sample = {k: v for k, v in sample.items() if v is not None}
        self.base_dir.mkdir(parents=True, exist_ok=True)
        with open(self.edits_file, "a") as f:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
        return sample

    def prune_audio(self, now: float | None = None) -> int:
        """Delete saved audio older than audio_days; return how many."""
        if not self.audio_dir.is_dir():
            return 0
        cutoff = (now or time.time()) - self.audio_days * 86400
        removed = 0
        for p in self.audio_dir.glob("*.flac"):
            try:
                if p.stat().st_mtime < cutoff:
                    p.unlink()
                    removed += 1
            except OSError:
                pass
        return removed


def read_clipboard() -> str | None:
    """Current clipboard text (Wayland, then X11), or None if unreadable."""
    for argv in (["wl-paste", "--no-newline"], ["xclip", "-o", "-selection", "clipboard"]):
        try:
            # stdin closed: `xclip` may be a wrapper that reads stdin before
            # anything else, even for -o (the OSC 52 copy wrapper once did),
            # and with a terminal as stdin it waits until the timeout.
            r = subprocess.run(argv, capture_output=True, text=True, timeout=5,
                               stdin=subprocess.DEVNULL)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if r.returncode == 0:
            return r.stdout
    return None


def save_edit(history: History, edited: str | None, n: int = 1) -> str:
    """Store `edited` as the corrected version of dictation #n; return a message."""
    if edited is None:
        return "Could not read the clipboard (need wl-paste or xclip)"
    edited = edited.strip("\n")
    if not edited.strip():
        return "Clipboard is empty: copy your edited text first"
    entry = history.nth_text(n)
    if entry is None:
        return f"No dictation #{n} in history"
    if edited == entry["text"].strip("\n"):
        return f"Clipboard matches dictation #{n} unchanged; copy your edited version first"
    sample = history.record_edit(edited, n)
    return (f"Saved edit of #{n} ({sample['post_cmd']}, {sample['dictation_ts']}): "
            f"{len(sample['ai_text'])} → {len(edited)} chars in {history.edits_file}")


def format_history(entries: list, width: int = 90) -> str:
    """One line per entry, most recent last, numbered for `repaste N`."""
    if not entries:
        return "No dictation history"
    with_text = [e for e in entries if e.get("text")]
    rank = {id(e): len(with_text) - i for i, e in enumerate(with_text)}
    lines = []
    for e in entries:
        num = f"{rank[id(e)]:>3}" if id(e) in rank else "  -"
        ts = e.get("ts", "")[5:16].replace("T", " ")
        text = (e.get("text") or f"[{e.get('status', 'no text')}]").replace("\n", " ⏎ ")
        if len(text) > width:
            text = text[:width - 1] + "…"
        warn = " ⚠" if e.get("warnings") else ""
        lines.append(f"{num}  {ts}  {e.get('mode', '?'):<9} {e.get('duration_s', 0):5.1f}s{warn}  {text}")
    return "\n".join(lines)


# Maximum characters to paste in one chunk to avoid terminal buffer issues
PASTE_CHUNK_SIZE = 300


# ydotool 1.0 changed the `key` syntax: 1.x takes `keycode:state` pairs
# ("29:1" presses left ctrl), 0.x takes key-name sequences ("ctrl+shift+v").
# Handing 0.x an argument like "29:0" does not fail — the name lookup misses
# and it falls back to the argument's first character, so the modifier reset
# typed "24511" (the leading digits of 29, 42, 56, 125, 126) at the cursor
# after every dictation. Detect the syntax rather than assuming 1.x.
YDOTOOL_KEYS = {
    # name: (1.x keycode, 0.x key name)
    "enter": (28, "enter"),
    "ctrl":  (29, "ctrl"),
    "shift": (42, "shift"),
    "v":     (47, "v"),
}

_ydotool_syntax: str | None = None


def ydotool_key_syntax() -> str:
    """Return "keycode" for ydotool >= 1.0, "name" for ydotool 0.x."""
    global _ydotool_syntax
    if _ydotool_syntax is None:
        syntax = "keycode"
        try:
            proc = subprocess.run(
                ["ydotool", "key", "--help"],
                capture_output=True, text=True, timeout=5,
            )
            help_text = (proc.stdout + proc.stderr).lower()
            if "keycode" not in help_text and "separated by plus" in help_text:
                syntax = "name"
        except Exception:
            pass  # keep the modern default
        log(f"ydotool key syntax: {syntax}")
        _ydotool_syntax = syntax
    return _ydotool_syntax


def _ydotool_combo(*keys: str) -> list:
    """argv tapping `keys` together, in whichever syntax this ydotool speaks."""
    if ydotool_key_syntax() == "keycode":
        codes = [YDOTOOL_KEYS[k][0] for k in keys]
        args = [f"{c}:1" for c in codes] + [f"{c}:0" for c in reversed(codes)]
    else:
        args = ["+".join(YDOTOOL_KEYS[k][1] for k in keys)]
    return ["ydotool", "key", *args]


def reset_modifier_keys():
    """Reset modifier keys to prevent stuck Ctrl/Alt/Shift states."""
    session_type = os.environ.get("XDG_SESSION_TYPE", "").lower()
    try:
        if session_type == "wayland":
            if ydotool_key_syntax() != "keycode":
                # ydotool 0.x has no release-without-press: `key ctrl` taps the
                # modifier, which is worse than leaving a stuck one alone.
                return
            # Release all modifiers via ydotool
            # 29=ctrl, 42=shift, 56=alt, 125=Super_L, 126=Super_R
            subprocess.run(
                ["ydotool", "key", "29:0", "42:0", "56:0", "125:0", "126:0"],
                capture_output=True,
                timeout=2
            )
        else:
            # X11: use xdotool keyup for all modifiers
            subprocess.run(
                ["xdotool", "keyup", "ctrl", "shift", "alt", "super"],
                capture_output=True,
                timeout=2
            )
    except Exception:
        pass  # Best effort


def _wm_class_for_window(win_id: str) -> str:
    try:
        out = subprocess.run(
            ["xprop", "-id", win_id, "WM_CLASS"],
            capture_output=True, text=True, timeout=2,
        ).stdout
        return " ".join(m.lower() for m in re.findall(r'"([^"]+)"', out))
    except Exception:
        return ""


def _emacs_insert(text: str, target_window_id: str | None = None) -> bool:
    """Insert text into the Emacs frame matching target_window_id, falling
    back to the first visible frame, without stealing window focus. Returns
    True on success.

    A bare `(insert ...)` from emacsclient runs in the server's internal
    " *server*" buffer (invisible), so we explicitly target a frame's
    selected window's buffer. With more than one visible Emacs frame,
    `visible-frame-list` order is NOT focus order — picking "the first
    visible frame" silently inserts into whichever frame happens to sort
    first rather than the one that was actually focused. Matching on the
    frame's `outer-window-id` (the same X11 window ID xdotool reports)
    against the window that was focused when recording started fixes that.
    """
    # Escape for elisp string: backslashes and double quotes only.
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    wid = target_window_id if target_window_id and target_window_id.isdigit() else None
    wid_lookup = (
        f'(seq-find (lambda (f) (equal (frame-parameter f \'outer-window-id) "{wid}")) (visible-frame-list))'
        if wid else "nil"
    )
    elisp = (
        f'(let* ((frame (or {wid_lookup} (car (visible-frame-list)) (selected-frame)))'
        '       (win (frame-selected-window frame))'
        '       (buf (window-buffer win)))'
        '  (with-current-buffer buf'
        f'    (goto-char (window-point win))'
        f'    (insert "{escaped}")'
        f'    (set-window-point win (point))'
        f'    (buffer-name buf)))'
    )
    try:
        result = subprocess.run(
            ["emacsclient", "-e", elisp],
            check=True, capture_output=True, text=True, timeout=10,
        )
        log(f"emacsclient inserted into buffer {result.stdout.strip()}")
        return True
    except Exception as e:
        log(f"emacsclient insert failed ({e}); falling back to focus+paste")
        return False


def type_text(text: str, target_window_id: str | None = None):
    """Insert text using clipboard paste (more reliable than simulated typing).

    Simulated typing with xdotool/ydotool can drop or reorder characters when
    applications can't keep up with the keystroke rate. Clipboard paste is
    atomic and much more reliable.

    For very long text, paste in chunks to avoid terminal buffer issues.

    If target_window_id is provided (X11 only), routes the paste back to the
    window that was focused when recording started, so the transcription lands
    in the right place even if focus moved during a slow AI rewrite. For Emacs
    targets we use emacsclient (no focus change). For other apps we save the
    currently focused window, activate the target, paste, then restore focus.
    """
    if not text:
        return

    if not adopt_graphical_env():
        log(f"WARNING: {NO_DISPLAY_MESSAGE}. Not typed ({len(text)} chars): {text}")
        notify("Cannot type: no graphical session. Restart the daemon from the desktop; "
               "'repaste' recovers this dictation.", "critical")
        return

    saved_focus_id: str | None = None
    target_is_terminal = False
    if target_window_id:
        target_class = _wm_class_for_window(target_window_id)
        target_is_terminal = any(c in X11_TERMINAL_APP_IDS for c in target_class.split())
        # Emacs: insert via emacsclient — no focus change at all.
        if "emacs" in target_class:
            if _emacs_insert(text, target_window_id):
                log(f"Inserted into Emacs via emacsclient ({len(text)} chars)")
                return
            # else: fall through to focus+paste

        # Other apps: save current focus, activate target, paste, restore.
        try:
            saved_focus_id = subprocess.run(
                ["xdotool", "getactivewindow"],
                capture_output=True, text=True, timeout=2,
            ).stdout.strip() or None
        except Exception:
            saved_focus_id = None
        try:
            subprocess.run(
                ["xdotool", "windowactivate", "--sync", target_window_id],
                check=True, capture_output=True, timeout=2,
            )
            log(f"Refocused target window {target_window_id} for paste "
                f"(will restore focus to {saved_focus_id})")
        except Exception as e:
            log(f"Target window {target_window_id} activate failed ({e}); "
                f"pasting into current focus")
            saved_focus_id = None  # don't restore if we didn't switch

    time.sleep(0.05)  # Brief delay for focus

    # Detect session type and use appropriate tool
    session_type = os.environ.get("XDG_SESSION_TYPE", "").lower()

    # Split into chunks for long text only when using xdotool type (non-terminal, non-emacs).
    # Terminal clipboard paste (xclip + Ctrl+Shift+V) is atomic — chunking causes rapid
    # save/restore cycles that freeze the X11 clipboard and lock up terminal windows.
    if len(text) > PASTE_CHUNK_SIZE and not target_is_terminal:
        chunks = []
        remaining = text
        while remaining:
            # Try to break at word boundary within chunk size
            if len(remaining) <= PASTE_CHUNK_SIZE:
                chunks.append(remaining)
                break
            # Find last space within chunk size
            chunk = remaining[:PASTE_CHUNK_SIZE]
            last_space = chunk.rfind(' ')
            if last_space > PASTE_CHUNK_SIZE // 2:
                # Break at word boundary
                chunks.append(remaining[:last_space + 1])
                remaining = remaining[last_space + 1:]
            else:
                # No good word boundary, just break at chunk size
                chunks.append(chunk)
                remaining = remaining[PASTE_CHUNK_SIZE:]
        log(f"Splitting {len(text)} chars into {len(chunks)} chunks")
    else:
        chunks = [text]

    for i, chunk in enumerate(chunks):
        if not chunk:
            continue

        try:
            if session_type == "wayland":
                _paste_wayland(chunk)
            else:
                _paste_x11(chunk)

            if len(chunks) > 1 and i < len(chunks) - 1:
                # Delay between chunks to let terminal process
                time.sleep(0.15)
        except Exception as e:
            log(f"Paste error on chunk {i+1}/{len(chunks)}: {e}")
            reset_modifier_keys()
            return

    # Always reset modifier keys after pasting to prevent stuck state
    reset_modifier_keys()

    if saved_focus_id and saved_focus_id != target_window_id:
        try:
            subprocess.run(
                ["xdotool", "windowactivate", "--sync", saved_focus_id],
                check=True, capture_output=True, timeout=2,
            )
            log(f"Restored focus to {saved_focus_id}")
        except Exception as e:
            log(f"Focus restore to {saved_focus_id} failed: {e}")

    log(f"Pasted ({len(text)} chars): {text}")


TERMINAL_APP_IDS = {
    "com.mitchellh.ghostty", "ghostty",
    "gnome-terminal", "gnome-terminal-server",
    "xterm", "urxvt", "alacritty", "kitty", "konsole",
    "terminator", "tilix", "xfce4-terminal", "lxterminal",
    "st", "foot", "wezterm", "rio", "contour", "org.gnome.terminal",
}


# Focused-window probe for GNOME Wayland, served by the bundled shell extension
# (gnome-extension/dictation-focus@local). GNOME exposes focus nowhere else:
# XWayland never sets _NET_ACTIVE_WINDOW, so `xdotool getactivewindow` always
# fails, and org.gnome.Shell.Introspect.GetWindows / GetRunningApplications /
# Eval are all access-denied. Without the extension every window looks like a
# non-terminal and long dictations get typed keystroke-by-keystroke.
GNOME_FOCUS_BUS = "org.local.DictationFocus"
GNOME_FOCUS_PATH = "/org/local/DictationFocus"

_gnome_focus_warned = False


def _focused_wm_class_gnome() -> str | None:
    """Focused window's WM_CLASS via the shell extension, or None if unavailable.

    None means "don't know" (not GNOME, extension missing, disabled by a GNOME
    upgrade) and callers fall through to the other detection paths.
    """
    global _gnome_focus_warned
    if "gnome" not in os.environ.get("XDG_CURRENT_DESKTOP", "").lower():
        return None
    try:
        proc = subprocess.run(
            ["gdbus", "call", "--session", "--dest", GNOME_FOCUS_BUS,
             "--object-path", GNOME_FOCUS_PATH,
             "--method", f"{GNOME_FOCUS_BUS}.GetFocused"],
            capture_output=True, text=True, timeout=2,
        )
    except Exception as e:
        proc = None
        detail = str(e)
    else:
        detail = ' '.join((proc.stdout + proc.stderr).split())
    if proc is None or proc.returncode != 0:
        if not _gnome_focus_warned:
            _gnome_focus_warned = True
            log(f"GNOME focus probe unavailable ({detail[:160]}); "
                f"enable the dictation-focus@local extension for terminal detection")
        return None
    m = re.match(r"\('(.*)',\)$", proc.stdout.strip())
    return m.group(1).lower() if m else None


def _is_terminal_focused_wayland():
    """Check if the focused Wayland window is a terminal emulator."""
    import re as _re

    # --- GNOME: bundled shell extension ---
    wm_class = _focused_wm_class_gnome()
    if wm_class is not None:
        log(f"paste: focused window class {wm_class!r}")
        return any(c in TERMINAL_APP_IDS for c in wm_class.split())

    # --- Sway ---
    try:
        result = subprocess.run(
            ["swaymsg", "-t", "get_tree"],
            capture_output=True, text=True, timeout=2
        )
        if result.returncode == 0:
            tree = json.loads(result.stdout)
            def find_focused(node):
                if node.get("focused"):
                    return node.get("app_id", "").lower()
                for child in node.get("nodes", []) + node.get("floating_nodes", []):
                    found = find_focused(child)
                    if found is not None:
                        return found
                return None
            app_id = find_focused(tree)
            if app_id:
                return app_id in TERMINAL_APP_IDS
    except Exception:
        pass

    # --- GNOME / generic: xdotool + xprop via XWayland compatibility layer ---
    try:
        win_id = subprocess.run(
            ["xdotool", "getactivewindow"],
            capture_output=True, text=True, timeout=2
        ).stdout.strip()
        if win_id:
            xprop_out = subprocess.run(
                ["xprop", "-id", win_id, "WM_CLASS"],
                capture_output=True, text=True, timeout=2
            ).stdout
            # WM_CLASS(STRING) = "ghostty", "com.mitchellh.ghostty"
            for cls in _re.findall(r'"([^"]+)"', xprop_out):
                if cls.lower() in TERMINAL_APP_IDS:
                    return True
    except Exception:
        pass

    return False


def _run_ydotool(argv: list, timeout: int):
    """Run a ydotool command, raising with its own diagnostics on failure.

    ydotool prints socket errors to stdout rather than stderr (see
    Client/ydotool.c), so both streams have to be captured to learn why a
    call failed — discarding them turns "wrong socket path" into a bare
    "exit status 2".
    """
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        detail = ' '.join((proc.stdout + proc.stderr).split()) or "no output"
        raise RuntimeError(
            f"{' '.join(argv[:2])} failed (exit {proc.returncode}): {detail}"
        )


def _ydotool_type(text: str):
    """Type text with ydotool, replacing \\n with Enter key events.

    ydotool maps \\n (0x0a) to KEY_LINEFEED rather than KEY_ENTER, which
    triggers Ctrl+J in Emacs and other apps. Split on newlines and send
    explicit Enter key (keycode 28) between segments.

    Text is folded to ASCII first; see to_ascii for why.
    """
    ascii_text = to_ascii(text)
    if ascii_text != text:
        folded = ' '.join(sorted({c for c in text if not c.isascii()}))
        log(f"ydotool: folded non-ASCII to ASCII: {folded}")

    parts = ascii_text.split('\n')
    for i, part in enumerate(parts):
        if part:
            _run_ydotool(
                ["ydotool", "type", "--key-delay", "10", "--", part], timeout=60
            )
        if i < len(parts) - 1:
            _run_ydotool(_ydotool_combo("enter"), timeout=5)


def _save_clipboard(argv: list) -> bytes | None:
    """Current clipboard contents, to restore after a paste, or None.

    Only a courtesy, so any failure returns None rather than aborting the
    paste: a failed save used to send the text to the typing fallback,
    which presses Enter for each newline. stdin is closed for the reason
    given in read_clipboard.
    """
    try:
        # Short timeout: a slow clipboard owner shouldn't delay every paste.
        r = subprocess.run(argv, capture_output=True, timeout=0.5,
                           stdin=subprocess.DEVNULL)
    except Exception as e:
        log(f"paste: could not save the clipboard ({e}); it won't be restored")
        return None
    return r.stdout if r.returncode == 0 else None


def _one_line_for_terminal(text: str) -> str:
    """Text to type into a terminal when clipboard paste has failed.

    Typed keystrokes can't carry a literal newline: each one is Enter, which
    runs a shell command or submits a Claude Code prompt early, and there is
    no key that inserts a newline in every terminal program (Claude Code
    takes Shift+Enter, a shell does not). So join the lines, dropping the
    bullet markers, and keep every word.
    """
    if "\n" not in text:
        return text
    lines = (re.sub(r"^\s*- ", "", line).strip() for line in text.split("\n"))
    return " ".join(line for line in lines if line)


def _paste_wayland(text: str):
    """Paste text on Wayland, using clipboard paste for terminals and ydotool type otherwise.

    Terminals are susceptible to PTY buffer overflow when ydotool type simulates
    keystrokes faster than they can process. Clipboard paste (Ctrl+Shift+V) is
    atomic and avoids this. Other apps (Emacs, browsers, etc.) handle simulated
    keystrokes fine, and some don't support Ctrl+Shift+V.
    """
    if _is_terminal_focused_wayland():
        log("paste: terminal detected, using wl-copy + Ctrl+Shift+V")
        wl_proc = None
        try:
            saved_clip = _save_clipboard(["wl-paste", "--no-newline"])

            # wl-copy stays alive as the Wayland clipboard owner and never exits,
            # so use Popen (matching _paste_x11's xclip approach).
            wl_proc = subprocess.Popen(
                ["wl-copy"],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            wl_proc.stdin.write(text.encode("utf-8"))
            wl_proc.stdin.close()

            # Small delay to let wl-copy register as clipboard owner
            time.sleep(0.05)

            # Paste with Ctrl+Shift+V
            subprocess.run(
                _ydotool_combo("ctrl", "shift", "v"),
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5
            )
            log("paste: Ctrl+Shift+V sent")

            # Brief delay to let paste complete before restoring clipboard
            time.sleep(0.1)

            # Kill our wl-copy instance before restoring previous clipboard
            wl_proc.terminate()
            wl_proc.wait(timeout=1)
            wl_proc = None

            # Restore previous clipboard
            if saved_clip is not None:
                restore_proc = subprocess.Popen(
                    ["wl-copy"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                restore_proc.stdin.write(saved_clip)
                restore_proc.stdin.close()

            return
        except FileNotFoundError:
            log("wl-copy/wl-paste not found, falling back to ydotool type")
        except Exception as e:
            log(f"Clipboard paste failed ({e}), falling back to ydotool type")
        finally:
            if wl_proc is not None:
                wl_proc.terminate()

        # Terminal clipboard paste failed — ydotool type directly
        log("paste: terminal clipboard failed, falling back to _ydotool_type"
            " on one line")
        _ydotool_type(_one_line_for_terminal(text))
        return

    # Non-terminal: try xdotool type first — it handles \t and \n correctly and
    # works for X11/XWayland apps (Emacs, etc.) running under GNOME Wayland.
    try:
        win_id = subprocess.run(
            ["xdotool", "getactivewindow"],
            capture_output=True, text=True, timeout=2
        ).stdout.strip()
        if win_id:
            log(f"paste: non-terminal X11 window {win_id}, using xdotool type")
            subprocess.run(
                ["xdotool", "type", "--clearmodifiers", "--delay", "20", "--", text],
                check=True, capture_output=True, timeout=60
            )
            return
    except Exception:
        pass

    log("paste: native Wayland non-terminal, using _ydotool_type")
    _ydotool_type(text)


X11_TERMINAL_APP_IDS = {
    "com.mitchellh.ghostty", "ghostty", "gnome-terminal", "gnome-terminal-server",
    "xterm", "urxvt", "alacritty", "kitty", "konsole",
    "terminator", "tilix", "xfce4-terminal", "lxterminal",
    "st", "foot", "wezterm", "rio", "contour", "cool-retro-term",
}


def _xdotool_type(text: str):
    """Type text with xdotool, replacing \\n with Return key events.

    xdotool type maps \\n (0x0a) to XK_Linefeed which is C-j in Emacs,
    not the Return key. Split on newlines and send explicit Return between.
    """
    parts = text.split('\n')
    for i, part in enumerate(parts):
        if part:
            subprocess.run(
                ["xdotool", "type", "--clearmodifiers", "--delay", "20", "--", part],
                check=True, capture_output=True, timeout=60,
            )
        if i < len(parts) - 1:
            subprocess.run(
                ["xdotool", "key", "--clearmodifiers", "Return"],
                check=True, capture_output=True, timeout=5,
            )


def _paste_x11(text: str):
    """Paste text on X11 using the best method for the focused app.

    - Terminals: xclip + Ctrl+Shift+V (atomic, preserves all characters)
    - Emacs: xclip + Shift+Insert (= clipboard-yank, inserts text literally
      including \\n and \\t without triggering key bindings)
    - Other: _xdotool_type with \\n split to Return key events
    """
    # Detect focused window using two-step xdotool + xprop (more reliable than
    # the compound "getactivewindow getwindowclassname" form which can silently
    # return empty on some X11 configurations).
    win_class = ""
    try:
        win_id = subprocess.run(
            ["xdotool", "getactivewindow"],
            capture_output=True, text=True, timeout=2
        ).stdout.strip()
        if win_id:
            xprop_out = subprocess.run(
                ["xprop", "-id", win_id, "WM_CLASS"],
                capture_output=True, text=True, timeout=2
            ).stdout
            # WM_CLASS(STRING) = "instance", "Class" — check both components
            classes = [m.lower() for m in re.findall(r'"([^"]+)"', xprop_out)]
            win_class = " ".join(classes)
            log(f"paste: X11 window {win_id} WM_CLASS={win_class!r}")
    except Exception as e:
        log(f"paste: window detection error: {e}")

    is_terminal = any(c in X11_TERMINAL_APP_IDS for c in win_class.split())
    is_emacs = "emacs" in win_class

    if is_terminal or is_emacs:
        label = "terminal" if is_terminal else "emacs"
        log(f"paste: {label} ({win_class}), using xclip clipboard paste")
        xclip_proc = None
        try:
            saved_clip = _save_clipboard(["xclip", "-selection", "clipboard", "-o"])

            # xclip stays alive as X11 clipboard owner; use Popen, don't wait.
            xclip_proc = subprocess.Popen(
                ["xclip", "-selection", "clipboard"],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            xclip_proc.stdin.write(text.encode("utf-8"))
            xclip_proc.stdin.close()

            time.sleep(0.05)

            if is_terminal:
                # Terminals: Ctrl+Shift+V (bracketed paste, newlines literal)
                subprocess.run(
                    ["xdotool", "key", "--clearmodifiers", "ctrl+shift+v"],
                    check=True, capture_output=True, timeout=5
                )
            else:
                # Emacs: Shift+Insert = clipboard-yank, inserts text literally
                # including \n and \t without triggering any key bindings.
                subprocess.run(
                    ["xdotool", "key", "--clearmodifiers", "shift+Insert"],
                    check=True, capture_output=True, timeout=5
                )

            time.sleep(0.1)

            xclip_proc.terminate()
            xclip_proc.wait(timeout=1)
            xclip_proc = None

            if saved_clip is not None:
                restore_proc = subprocess.Popen(
                    ["xclip", "-selection", "clipboard"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                restore_proc.stdin.write(saved_clip)
                restore_proc.stdin.close()

            return
        except FileNotFoundError:
            log("xclip not found, falling back to xdotool type")
        except Exception as e:
            log(f"Clipboard paste failed ({e}), falling back to xdotool type")
        finally:
            if xclip_proc is not None:
                xclip_proc.terminate()

    if is_terminal:
        log("paste: terminal clipboard failed, falling back to _xdotool_type"
            " on one line")
        _xdotool_type(_one_line_for_terminal(text))
        return

    # Other apps: xdotool type with \n → Return (avoids XK_Linefeed/Ctrl+J)
    log(f"paste: other app ({win_class}), using _xdotool_type")
    _xdotool_type(text)


def uses_ollama_backend(argv: list) -> bool:
    """True if a post-cmd argv selects llm-rewrite's Ollama backend."""
    for i, arg in enumerate(argv):
        if arg == "--backend=local" or (arg == "--backend" and argv[i + 1:i + 2] == ["local"]):
            return True
    return False


def make_remote_backend():
    """The RemoteBackend for this machine, or None if remote use is off here."""
    if not REMOTE_ENABLED or os.environ.get("DICTATION_REMOTE", "1") == "0":
        return None
    if socket.gethostname().lower() == REMOTE_SERVER_HOSTNAME.lower():
        return None  # this is the GPU machine; its local model is the fast one
    hosts_env = os.environ.get("DICTATION_REMOTE_HOSTS")
    hosts = [h.strip() for h in hosts_env.split(",") if h.strip()] if hosts_env is not None else REMOTE_SSH_HOSTS
    if not hosts:
        return None
    return RemoteBackend(hosts, REMOTE_WHISPER_PORT, REMOTE_OLLAMA_PORT, log=log)


class DictationDaemon:
    def __init__(self):
        self.recording = False
        self.paused = False  # only while recording: mic stopped, audio so far kept
        self.audio_data = []
        self.stream = None
        self.running = True
        self.lock = threading.Lock()

        # Batch post-processing command — restored from file if present
        self.batch_post_cmd: list = self._load_post_cmd()

        # When set, holds {"post_cmd": list, "streaming_mode": bool} to restore
        # after the next completed transcription (one-shot mode support).
        self.one_shot_restore: dict | None = None

        # Streaming mode state
        self.streaming_mode = False  # False = batch mode, True = streaming mode
        self.transcribe_queue = Queue()  # Queue for phrase transcription
        self.transcribe_thread = None
        self.previous_text = ""        # Previous transcription for context conditioning
        self.vad = None                # StreamingVAD, loaded in run(); None = RMS fallback
        self.reframer = Reframer()
        self.segmenter = PhraseSegmenter()
        self.seg_lock = threading.Lock()  # segmenter is fed by the audio thread
        self.session_texts: list = []     # streaming: phrases typed this recording
        self.session_audio: list = []     # streaming: raw audio of this recording (for history)

        # Input device, and mic health (updated by the audio callback).
        self.audio_device = parse_device_setting(
            os.environ.get("DICTATION_AUDIO_DEVICE", AUDIO_DEVICE))
        self.device_name = ""
        self.recording_id = 0
        self.last_audio_time = None
        self.resumed_at = 0.0  # monotonic time of the last resume, 0 = never paused
        self.session_peak = 0.0
        self.mic_warned = False
        self._status_logged = False

        self.last_model_desc = ""  # model that transcribed the latest recording, for history
        self.local = LocalServer(LOCAL_SERVER_PORT, log=log)
        self.remote = make_remote_backend()
        self._server_warned = False  # one "no server" notification per recording
        self.history = History(HISTORY_DIR) if HISTORY_ENABLED else None

        # Window that was focused when batch recording started. Used to refocus
        # before pasting so the user can switch windows during slow AI rewrites.
        self.target_window_id: str | None = None

    def _transcribe(self, audio_file, *, remote_wait_s: float = REMOTE_BATCH_WAIT_S, **kwargs):
        """Transcribe audio_file on a Whisper server; returns (segments, None).

        Uses the remote server when its tunnel is up (waiting at most
        remote_wait_s for one that is still connecting), else this machine's
        server. Raises ServerUnavailable if neither can take it.
        """
        if self.remote is not None:
            try:
                segments, self.last_model_desc = self.remote.transcribe(
                    audio_file, max_wait_s=remote_wait_s, **kwargs)
                return segments, None
            except RemoteNotReady:
                pass  # offline or backing off; the backend logged it once
            except ServerUnavailable as e:
                log(f"Remote transcription failed ({e}); using the local server")
        segments, self.last_model_desc = self.local.transcribe(audio_file, **kwargs)
        return segments, None

    def _warn_no_server(self, e: Exception):
        log(f"No Whisper server could transcribe: {e}")
        if not self._server_warned:
            self._server_warned = True
            notify("⚠️ Whisper server not running (run ./install.sh)", "critical")

    def audio_callback(self, indata, frames, time_info, status):
        """Audio stream callback."""
        if not self.recording or self.paused:
            return

        audio_chunk = indata.copy()
        self.last_audio_time = time.monotonic()
        if len(audio_chunk):
            self.session_peak = max(self.session_peak, float(np.max(np.abs(audio_chunk))))
        if status and not self._status_logged:
            self._status_logged = True
            log(f"Audio input status: {status}")

        if not self.streaming_mode:
            # Batch mode: just accumulate audio
            if len(self.audio_data) == 0:
                log("First audio chunk received")
            self.audio_data.append(audio_chunk)
            return

        # Streaming mode: score 32ms frames with the VAD and let the
        # segmenter decide phrase boundaries (see PhraseSegmenter).
        self.session_audio.append(audio_chunk)
        with self.seg_lock:
            for frame in self.reframer.push(audio_chunk[:, 0]):
                for item in self.segmenter.feed(frame, self._speech_prob(frame)):
                    self.transcribe_queue.put(item)

    def _speech_prob(self, frame: np.ndarray) -> float:
        """Speech probability for one frame: Silero, or an RMS gate if it's unavailable."""
        if self.vad is not None:
            try:
                return self.vad(frame)
            except Exception as e:
                log(f"Streaming VAD failed ({e}); falling back to RMS gate")
                self.vad = None
        return 1.0 if float(np.sqrt(np.mean(frame ** 2))) >= SILENCE_THRESHOLD else 0.0

    def _reset_streaming_state(self):
        """Fresh segmenter/VAD state; caller holds seg_lock or the stream is stopped."""
        self.reframer = Reframer()
        self.segmenter = PhraseSegmenter()
        if self.vad is not None:
            self.vad.reset()

    def streaming_transcribe_worker(self):
        """Background worker to transcribe phrases in streaming mode."""
        while self.recording or not self.transcribe_queue.empty():
            try:
                item = self.transcribe_queue.get(timeout=0.1)
            except Empty:
                continue

            # Items are (audio, pause_s). audio is a 1-D array from the
            # segmenter, or a list of callback blocks (batch -> streaming switch).
            audio, silence_duration = item
            if isinstance(audio, list):
                if not audio:
                    continue
                audio = np.concatenate(audio, axis=0)
            audio = np.asarray(audio, dtype=np.float32).reshape(-1)
            duration = len(audio) / SAMPLE_RATE

            if duration < MIN_PHRASE_DURATION:
                continue

            audio, _ = normalize_audio(audio)

            # Save and transcribe
            temp_file = STATE_DIR / f"phrase_{time.time()}.wav"
            try:
                sf.write(str(temp_file), audio, SAMPLE_RATE)
                start = time.time()

                # Use previous transcription as context to help Whisper understand continuity
                # This helps it know "create" might continue with "me a picture"
                context_prompt = INITIAL_PROMPT
                if self.previous_text:
                    # Append recent text (last ~100 chars) to give context
                    recent_context = self.previous_text[-100:].strip()
                    context_prompt = f"{INITIAL_PROMPT}\n{recent_context}"

                segments, _ = self._transcribe(
                    temp_file,
                    remote_wait_s=REMOTE_STREAMING_WAIT_S,
                    beam_size=5,
                    language="en",
                    vad_filter=True,
                    initial_prompt=context_prompt,
                    condition_on_previous_text=False,  # We provide context via initial_prompt instead
                    repetition_penalty=1.1,  # Penalize repeated tokens
                    no_repeat_ngram_size=3,  # Prevent 3-gram repetitions
                )
                raw_text = " ".join(seg.text for seg in segments).strip()
                text = normalize_whitespace(raw_text)
                text = apply_replacements(text)
                text = strip_hallucinations(text)
                text = strip_trailing_ellipsis(text)

                # Strip punctuation for:
                # 1. Intentional pauses (longer silence) - user pausing to paste/think
                # 2. Short phrases (1-2 words) - unlikely to be complete sentences
                word_count = len(text.split())
                should_strip = (silence_duration >= PAUSE_PUNCTUATION_THRESHOLD or
                               word_count <= 2)

                if should_strip:
                    text = strip_trailing_punctuation(text)
                    reason = "short phrase" if word_count <= 2 else "long pause"
                    log(f"Phrase ({duration:.1f}s, pause {silence_duration:.1f}s) transcribed in {time.time() - start:.2f}s: {text} [punct stripped: {reason}]")
                else:
                    log(f"Phrase ({duration:.1f}s, pause {silence_duration:.1f}s) transcribed in {time.time() - start:.2f}s: {text}")

                if text:
                    type_text(text + " ")  # Add space between phrases
                    self.session_texts.append(text)
                    # Update context for next phrase
                    self.previous_text = (self.previous_text + " " + text).strip()
                    # Keep context from getting too long
                    if len(self.previous_text) > 500:
                        self.previous_text = self.previous_text[-300:]
            except ServerUnavailable as e:
                self._warn_no_server(e)
            except Exception as e:
                log(f"Phrase transcription error: {e}")
            finally:
                temp_file.unlink(missing_ok=True)

    def start_recording(self):
        """Start recording audio."""
        with self.lock:
            if self.recording:
                return "Already recording"

            self.audio_data = []
            self._reset_streaming_state()
            self.session_texts = []
            self.session_audio = []
            self.previous_text = ""  # Reset context for new recording session
            self.session_peak = 0.0
            self.last_model_desc = ""
            self._server_warned = False
            self.last_audio_time = None
            self.resumed_at = 0.0
            self.paused = False
            self.mic_warned = False
            self._status_logged = False
            device_index = self._resolve_device()
            self.recording = True

            # Capture the currently focused window so we can refocus it before
            # pasting. Lets the user start dictation, then switch away and do
            # other work while transcription / AI rewrite runs.
            # Only meaningful in batch mode — streaming pastes immediately.
            self.target_window_id = None
            if not self.streaming_mode:
                try:
                    win_id = subprocess.run(
                        ["xdotool", "getactivewindow"],
                        capture_output=True, text=True, timeout=2,
                    ).stdout.strip()
                    if win_id:
                        self.target_window_id = win_id
                        log(f"Captured target window: {win_id}")
                except Exception as e:
                    log(f"Target window capture failed: {e}")

            try:
                self.stream = sd.InputStream(
                    samplerate=SAMPLE_RATE,
                    channels=CHANNELS,
                    dtype=np.float32,
                    callback=self.audio_callback,
                    device=device_index
                )
                self.stream.start()
            except Exception as e:
                self.recording = False
                self.stream = None
                log(f"Could not open input device {self.device_name!r}: {e}")
                notify(f"⚠️ Mic error: {e}", "critical")
                return f"Mic error: {e}"

            self.recording_id += 1
            threading.Thread(target=self._mic_watchdog, args=(self.recording_id,),
                             daemon=True).start()
            self._prepare_servers()

            # Start streaming transcription worker if in streaming mode
            if self.streaming_mode:
                self.transcribe_thread = threading.Thread(
                    target=self.streaming_transcribe_worker,
                    daemon=True
                )
                self.transcribe_thread.start()

        mode_str = "streaming" if self.streaming_mode else "batch"
        self.recording_start_time = time.time()
        log(f"Recording started ({mode_str} mode, input: {self.device_name})")
        notify(f"🎤 Recording ({mode_str})...", "low")
        return "Recording"

    def _prepare_servers(self):
        """Get a Whisper server ready while the user speaks; never blocks."""
        if self.remote is not None:
            # Connect now, so the tunnel is ready at stop.
            threading.Thread(target=self.remote.prepare, daemon=True).start()
        if self.remote is None or self.remote.known_down():
            # The local server will do this one: have systemd start it
            # now so its model loads while the user speaks.
            self.local.warm()

    def toggle_pause(self) -> str:
        """Pause the recording, or resume it if paused.

        The audio on both sides of a pause is one recording: it is transcribed
        and rewritten together at stop.
        """
        with self.lock:
            if not self.recording:
                response, note, sound = "Not recording", "Not recording, nothing to pause", None
            elif self.paused:
                response, note, sound = self._resume()
            else:
                response, note, sound = self._pause()
        log(f"Pause toggled: {response}")
        notify(note, "normal")
        if sound:
            play_sound(sound)
        return response

    def _pause(self) -> tuple:
        """Stop the mic, keeping the audio so far. Caller holds self.lock."""
        self.paused = True
        # The stream is stopped, not closed: nothing said meanwhile is captured,
        # and resuming reuses the same input.
        self.stream.stop()
        if self.streaming_mode:
            # Type what was said before the interruption now.
            with self.seg_lock:
                for item in self.segmenter.flush(0.0):
                    self.transcribe_queue.put(item)
                self._reset_streaming_state()
        return "Paused", "⏸️ Paused (Super+C resumes, Super+Z finishes)", "audio-volume-change"

    def _resume(self) -> tuple:
        """Restart the mic. Caller holds self.lock."""
        # A long pause outlives the SSH tunnel and a CPU machine's idle server.
        self._prepare_servers()
        self.resumed_at = time.monotonic()  # before the watchdog looks again
        try:
            self.stream.start()
        except Exception as e:
            # Stay paused: stopping still transcribes what was recorded before.
            log(f"Could not resume input {self.device_name!r}: {e}")
            return (f"Mic error: {e}",
                    f"⚠️ Could not resume: {e}. Super+Z finishes with what you recorded.", None)
        if self.audio_data and not self.streaming_mode:
            self.audio_data.append(
                np.zeros((int(PAUSE_JOIN_SECONDS * SAMPLE_RATE), CHANNELS), dtype=np.float32))
        self.paused = False
        return "Resumed", "🎤 Recording resumed", "message-new-instant"

    def _resolve_device(self):
        """PortAudio index for the configured input (None = default); sets device_name.

        Name matching is retried once after a PortAudio rescan, since PortAudio
        only sees devices that existed when the daemon started. A configured
        device that still can't be found falls back to the system default:
        recording from the wrong mic beats not recording at all, and the
        notification says which one is in use.
        """
        try:
            index, self.device_name = resolve_input_device(self.audio_device)
            return index
        except AudioDeviceError:
            refresh_audio_devices()
        try:
            index, self.device_name = resolve_input_device(self.audio_device)
            return index
        except AudioDeviceError as e:
            log(f"Input device: {e}; using system default")
            try:
                _, self.device_name = resolve_input_device(None)
            except AudioDeviceError:
                self.device_name = "default"
            notify(f"⚠️ Mic {self.audio_device!r} not found; using {self.device_name}", "normal")
            return None

    def _mic_watchdog(self, rec_id: int):
        """Warn once, mid-recording, if the mic delivers nothing or digital silence."""
        start = time.monotonic()
        while self.recording and self.recording_id == rec_id and not self.mic_warned:
            time.sleep(0.5)
            if self.paused:
                continue
            now = time.monotonic()
            last = self.last_audio_time
            problem = mic_problem(
                elapsed=now - start,
                since_audio=now - max(last if last is not None else start, self.resumed_at),
                peak=self.session_peak,
                got_audio=last is not None,
                device_name=self.device_name,
            )
            if problem and self.recording and not self.paused and self.recording_id == rec_id:
                self.mic_warned = True
                log(f"WARNING: {problem}")
                notify(f"⚠️ {problem}", "critical")

    def stop_recording(self) -> str:
        """Stop recording and transcribe."""
        log("Stop recording requested")
        with self.lock:
            if not self.recording:
                return "Not recording"

            was_streaming = self.streaming_mode
            self.recording = False
            self.paused = False
            log("Recording flag set to False")

            if self.stream:
                self.stream.stop()
                self.stream.close()
                self.stream = None

            if was_streaming:
                # Streaming mode: release the pending and open phrases.
                # End of dictation = keep punctuation (pause 0).
                with self.seg_lock:
                    for item in self.segmenter.flush(0.0):
                        self.transcribe_queue.put(item)
                # The worker exits once recording is False and the queue is
                # empty, which can happen before the flush above lands; start a
                # fresh one so the final phrase is still typed.
                if (not self.transcribe_queue.empty()
                        and not (self.transcribe_thread and self.transcribe_thread.is_alive())):
                    self.transcribe_thread = threading.Thread(
                        target=self.streaming_transcribe_worker, daemon=True)
                    self.transcribe_thread.start()
                audio_data = []  # Already transcribed in real-time
            else:
                # Batch mode: get accumulated audio
                audio_data = self.audio_data
                self.audio_data = []

        if was_streaming:
            # Wait for transcription worker to finish
            if self.transcribe_thread and self.transcribe_thread.is_alive():
                self.transcribe_thread.join(timeout=10)
            session_audio, self.session_audio = self.session_audio, []
            audio = np.concatenate(session_audio, axis=0) if session_audio else None
            text = " ".join(self.session_texts)
            status = "typed" if text else "no_speech"
            if not text and self._mic_was_silent():
                status = "mic_silent"
            elif not text and self._server_warned:
                status = "no_server"
            self._record_history(
                mode="streaming", audio=audio, text=text, raw_text=text, status=status)
            log("Streaming recording stopped")
            notify("⏹️ Done", "low")
            self._maybe_restore_one_shot()
            return "Stopped"

        # Batch mode processing
        if not audio_data:
            log("No audio captured")
            notify(f"⚠️ Mic delivered no audio ({self.device_name})", "critical")
            self._record_history(mode="batch", audio=None, text="", raw_text="",
                                 status="no_audio")
            return "No audio"

        audio = np.concatenate(audio_data, axis=0)
        raw_audio = audio  # `audio` is normalized/compressed below; history keeps the original
        duration = len(audio) / SAMPLE_RATE
        elapsed = time.time() - self.recording_start_time if hasattr(self, 'recording_start_time') else 0
        log(f"Captured {duration:.1f}s of audio (wall clock: {elapsed:.1f}s, chunks: {len(audio_data)})")

        if self._mic_was_silent():
            # Digital silence: Whisper would only hallucinate over it.
            log(f"Mic was silent for the whole recording (peak {self.session_peak:.6f}, "
                f"input: {self.device_name}); skipping transcription")
            notify(f"⚠️ Mic was silent ({self.device_name}): muted or wrong input?", "critical")
            self._record_history(mode="batch", audio=audio, text="", raw_text="",
                                 status="mic_silent")
            return "Mic silent"

        notify("⏹️ Transcribing...", "low")

        # Save raw audio immediately so it is never lost to a processing error.
        # Also keep a persistent copy of the uncompressed original for debugging
        # (AUDIO_FILE gets overwritten below with the compressed+padded version).
        sf.write(str(AUDIO_FILE), audio, SAMPLE_RATE)
        sf.write(str(LAST_RAW_AUDIO_FILE), audio, SAMPLE_RATE)

        # Normalize quiet mics before silence detection. Without this, a mic
        # whose peak is well below SILENCE_THRESHOLD will have its entire
        # recording classified as dead air and compressed to nothing.
        audio, gain = normalize_audio(audio)
        if gain > 1.0:
            log(f"Applied {gain:.1f}x gain (mic peak was {float(np.max(np.abs(audio/gain))):.4f})")

        # Collapse only genuinely long dead-air gaps (>LONG_PAUSE_TRIGGER) so
        # Whisper doesn't hallucinate over them; normal speech pauses are left
        # untouched (re-timing them degrades transcription).
        audio_tc, silence_removed, compression_events, silence_cutoff = compress_silence(audio)
        if silence_removed > 0.1:
            log(f"Compressed {silence_removed:.1f}s of dead air "
                f"(gaps >{LONG_PAUSE_TRIGGER:.0f}s collapsed to {LONG_PAUSE_KEEP:.0f}s, "
                f"adaptive cutoff {silence_cutoff:.4f})")
            # Map each compressed silence run across both timelines so a "missing
            # speech at Ns" report can be traced in raw vs. compressed audio.
            for ev in compression_events:
                log(
                    f"  silence run: raw {ev['raw_start']:.1f}-{ev['raw_end']:.1f}s "
                    f"({ev['raw_end'] - ev['raw_start']:.1f}s) → compressed at "
                    f"{ev['comp_pos']:.1f}s (-{ev['removed']:.1f}s); "
                    f"raw t>{ev['raw_end']:.1f}s maps to compressed t-{ev['removed']:.1f}s onward"
                )

        # Pad with trailing silence so VAD closes the final speech run and
        # Whisper finishes the final phrase before the audio ends.
        # Match audio dimensions (mono=1D, stereo=2D).
        silence_shape = (int(TAIL_PAD_SECONDS * SAMPLE_RATE),) + audio_tc.shape[1:]
        silence_pad = np.zeros(silence_shape, dtype=audio_tc.dtype)
        audio_padded = np.concatenate([audio_tc, silence_pad])

        # Re-write padded version for transcription
        sf.write(str(AUDIO_FILE), audio_padded, SAMPLE_RATE)

        warnings = []
        raw_transcript = ""
        cleaned_text = None
        try:
            start = time.time()
            transcribe_opts = dict(
                beam_size=5,
                language="en",
                initial_prompt=INITIAL_PROMPT,
                word_timestamps=True,  # Prevents skipping speech in long segments
                hallucination_silence_threshold=None,  # Disabled: was dropping real speech after pauses
            )
            segments, _ = self._transcribe(
                AUDIO_FILE,
                vad_filter=True,
                vad_parameters=dict(
                    threshold=VAD_THRESHOLD,
                    speech_pad_ms=VAD_SPEECH_PAD_MS,
                    min_silence_duration_ms=VAD_MIN_SILENCE_MS,
                ),
                **transcribe_opts,
            )
            # The user intentionally started recording, so an empty result means
            # VAD misjudged the audio (very quiet or noisy mic), not that nothing
            # was said. Fall back to decoding the untrimmed audio.
            if not any(seg.text.strip() for seg in segments):
                log("VAD returned no speech, retrying without it")
                segments, _ = self._transcribe(
                    AUDIO_FILE, vad_filter=False, **transcribe_opts
                )
            if segments:
                log(f"Segments: {len(segments)}, last ends at {segments[-1].end:.1f}s (audio: {duration:.1f}s)")
                prev_end = 0.0
                for i, seg in enumerate(segments):
                    gap = seg.start - prev_end
                    gap_flag = f" [GAP {gap:.1f}s]" if gap > 0.5 else ""
                    nsp = getattr(seg, 'no_speech_prob', None)
                    nsp_flag = f" [nsp={nsp:.2f}]" if nsp is not None else ""
                    log(f"  seg {i}: {seg.start:.1f}-{seg.end:.1f}s{gap_flag}{nsp_flag} {seg.text.strip()[:80]}")
                    prev_end = seg.end
                # Whole stretches the decoder skipped leave no word to inspect, only
                # a jump between segment times.
                gap_from = 0.0
                for seg in segments:
                    if seg.start - gap_from >= SEGMENT_GAP_WARN:
                        warnings.append(f"no text for {gap_from:.1f}-{seg.start:.1f}s")
                        log(f"  WARNING: no text decoded for {gap_from:.1f}-{seg.start:.1f}s "
                            f"({seg.start - gap_from:.1f}s) - speech was likely dropped here")
                    gap_from = seg.end
                # A word stretched over several seconds means the decoder skipped
                # the audio underneath it (window-end truncation) - speech was
                # dropped. Surface it; the log is the only trace it leaves.
                for seg in segments:
                    for w in (getattr(seg, 'words', None) or []):
                        if w.end - w.start >= LONG_WORD_WARN:
                            warnings.append(f"'{w.word.strip()}' spans {w.start:.1f}-{w.end:.1f}s")
                            log(f"  WARNING: '{w.word.strip()}' spans "
                                f"{w.start:.1f}-{w.end:.1f}s ({w.end - w.start:.1f}s) - "
                                f"speech was likely dropped here")
            # Drop segments where word rate is physically impossible (Whisper hallucination).
            # Normal max speech is ~5 words/sec; hallucinated filler appears at 8-15 words/sec.
            # Only apply to segments with >=3 words to avoid false positives on short real utterances.
            MAX_WORDS_PER_SEC = 6.0
            MIN_WORDS_FOR_RATE_CHECK = 3
            filtered_segments = []
            for seg in segments:
                duration = seg.end - seg.start
                words = len(seg.text.split())
                if duration > 0 and words >= MIN_WORDS_FOR_RATE_CHECK:
                    rate = words / duration
                    if rate > MAX_WORDS_PER_SEC:
                        log(f"Dropped implausible segment ({rate:.1f} words/sec, {duration:.1f}s): '{seg.text.strip()}'")
                        continue
                filtered_segments.append(seg)
            segments = filtered_segments
            segments = drop_trailing_high_nsp(segments)
            segments = drop_trailing_echo(segments)
            seg_texts = remove_segment_overlaps([seg.text for seg in segments])
            raw_text = " ".join(seg_texts).strip()
            text = normalize_whitespace(raw_text)
            text = apply_replacements(text)
            text = strip_hallucinations(text)
            text = strip_trailing_ellipsis(text)
            elapsed = time.time() - start
            if text != raw_text:
                log(f"Transcribed in {elapsed:.2f}s: {raw_text} → {text}")
            else:
                log(f"Transcribed in {elapsed:.2f}s: {text}")
            log(f"Raw transcript: {text}")
            raw_transcript = text
            text, cleaned_text = self._run_post_processor(text)
            text = text.rstrip('\n')
        except ServerUnavailable as e:
            self._warn_no_server(e)
            warnings.append(f"no Whisper server: {e}")
            text = ""
        except Exception as e:
            log(f"Transcription error: {e}")
            warnings.append(f"transcription error: {e}")
            text = ""
        finally:
            AUDIO_FILE.rename(LAST_AUDIO_FILE)

        status = "typed" if text else ("no_server" if self._server_warned else "no_speech")
        self._record_history(
            mode="batch", audio=raw_audio, text=text, raw_text=raw_transcript,
            status=status, warnings=warnings, cleaned_text=cleaned_text)

        if text:
            notify(f"✓ {text[:40]}..." if len(text) > 40 else f"✓ {text}", "low")
            target = self.target_window_id
            self.target_window_id = None
            type_text(text, target_window_id=target)
            self._maybe_restore_one_shot()
            return f"OK: {text}"
        else:
            self.target_window_id = None
            if status == "no_server":
                return "No Whisper server"
            notify("No speech detected", "normal")
            return "No speech"

    def _mic_was_silent(self) -> bool:
        return self.last_audio_time is not None and self.session_peak < DEAD_MIC_PEAK

    def _record_history(self, *, mode: str, audio, text: str, raw_text: str,
                        status: str, warnings: list | None = None,
                        cleaned_text: str | None = None):
        """Append this recording to the history; never let it break dictation."""
        if self.history is None:
            return
        try:
            entry = {
                "mode": mode,
                "duration_s": round(len(audio) / SAMPLE_RATE, 2) if audio is not None else 0.0,
                "status": status,
                "text": text,
                "model": self.last_model_desc,
                "input": self.device_name,
                "peak": round(self.session_peak, 5),
            }
            if raw_text != text:
                entry["raw_text"] = raw_text
            if mode == "batch" and self.batch_post_cmd:
                entry["post_cmd"] = shlex.join(self.batch_post_cmd)
            if cleaned_text:
                entry["cleaned_text"] = cleaned_text
            if warnings:
                entry["warnings"] = warnings
            self.history.record(entry, audio)
            self.history.prune_audio()
        except Exception as e:
            log(f"History not recorded: {e}")

    def repaste(self, n: int = 1) -> str:
        """Type the n-th most recent dictation (1 = latest) at the cursor again."""
        if self.history is None:
            return "History is disabled"
        entry = self.history.nth_text(n)
        if entry is None:
            return f"No dictation #{n} in history"
        type_text(entry["text"])
        return f"Repasted #{n}: {entry['text'][:60]}"

    def _load_post_cmd(self) -> list:
        try:
            raw = POST_CMD_FILE.read_text().strip()
            if raw and raw != "raw":
                argv = shlex.split(raw)
                if argv and argv[0] in POST_CMD_SAFELIST:
                    log(f"Restored post-cmd: {shlex.join(argv)}")
                    return argv
        except (OSError, ValueError):
            pass
        return list(DEFAULT_BATCH_POST_CMD)

    def _save_post_cmd(self):
        try:
            cmd = shlex.join(self.batch_post_cmd) if self.batch_post_cmd else "raw"
            POST_CMD_FILE.write_text(cmd)
        except OSError:
            pass

    def set_batch_post_cmd(self, args_str: str) -> str:
        args_str = args_str.strip()
        if args_str in ("", "raw"):
            with self.lock:
                self.batch_post_cmd = []
            self._save_post_cmd()
            return "Batch post-cmd: raw"
        try:
            argv = shlex.split(args_str)
        except ValueError as e:
            return f"Parse error: {e}"
        if not argv or argv[0] not in POST_CMD_SAFELIST:
            return (f"First token must be one of: "
                    f"{', '.join(sorted(POST_CMD_SAFELIST))} (or 'raw')")
        with self.lock:
            self.batch_post_cmd = argv
        self._save_post_cmd()
        if self.streaming_mode:
            log(f"Warning: post-cmd set to '{shlex.join(argv)}' but daemon is in streaming mode; it won't apply until batch mode is active")
        return f"Batch post-cmd: {shlex.join(argv)}"

    def get_batch_post_cmd(self) -> str:
        return shlex.join(self.batch_post_cmd) if self.batch_post_cmd else "raw"

    def set_one_shot(self, rec_mode: str, post_cmd_str: str) -> str:
        """Apply a temporary mode that auto-restores after the next completed transcription."""
        if rec_mode not in ("batch", "streaming"):
            return "one-shot requires rec_mode 'batch' or 'streaming'"
        with self.lock:
            self.one_shot_restore = {
                "post_cmd": list(self.batch_post_cmd),
                "streaming_mode": self.streaming_mode,
            }
        want_streaming = (rec_mode == "streaming")
        if self.streaming_mode != want_streaming:
            self.toggle_mode()
        self.set_batch_post_cmd(post_cmd_str)
        label = post_cmd_str.strip() or "raw"
        log(f"One-shot mode set: {rec_mode}/{label}")
        return f"One-shot: {label}"

    def _maybe_restore_one_shot(self):
        """If a one-shot mode was pending, restore the previous mode now."""
        with self.lock:
            restore = self.one_shot_restore
            if restore is None:
                return
            self.one_shot_restore = None
            self.batch_post_cmd = restore["post_cmd"]
            want_streaming = restore["streaming_mode"]
            self.streaming_mode = want_streaming
        self._save_post_cmd()
        restored_cmd = shlex.join(restore["post_cmd"]) if restore["post_cmd"] else "raw"
        log(f"One-shot restored to: {restored_cmd}")
        notify(f"↩ Restored: {restored_cmd}", "normal")

    def _run_post_processor(self, text: str) -> tuple[str, str | None]:
        """Rewrite `text` with the batch post-cmd.

        Returns (result, cleaned): `cleaned` is the intermediate text-clean
        output for two-stage wrappers like bulletize, or None.
        """
        cmd = list(self.batch_post_cmd)
        if not cmd:
            return text, None
        label = shlex.join(cmd)
        # Extend PATH so that `clip`, `text-clean`, and `bulletize` are found.
        # They live in ~/dev/claudecode_workflows/bin/ which may not be on the daemon's PATH.
        extra_bin = str(Path.home() / "dev" / "claudecode_workflows" / "bin")
        env = os.environ.copy()
        env["PATH"] = extra_bin + ":" + env.get("PATH", "")

        # Inject API credentials from ~/.claude/settings.json (absent in daemon env).
        # Also add the node bin dir so llm-rewrite can call the token helper.
        api_env, node_bin_dir = _read_claude_api_env()
        env.update(api_env)
        if node_bin_dir:
            env["PATH"] = node_bin_dir + ":" + env["PATH"]
        # bulletize writes its cleanup-stage output here (see BULLETIZE_CLEANED_OUT).
        STAGE_FILE.unlink(missing_ok=True)
        env["BULLETIZE_CLEANED_OUT"] = str(STAGE_FILE)
        env["LLM_REWRITE_LOG"] = "1"  # llm-rewrite reports path, model and time on stderr
        # `--backend local` means Ollama. Use the GPU machine's through the
        # tunnel when it is up; otherwise leave OLLAMA_HOST alone, which is the
        # behavior from before remote support (this machine's Ollama). The
        # Anthropic backend never involves the remote machine.
        if self.remote is not None and uses_ollama_backend(cmd):
            ollama = self.remote.ollama_host()
            if ollama:
                env["OLLAMA_HOST"] = ollama
                log(f"Rewrite via remote Ollama ({self.remote.server_desc or 'tunnel'})")
        try:
            notify(f"✏️ Rewriting ({label})...", "low")
            # Use --stdin to pipe text directly; avoids wl-copy blocking on clipboard write.
            proc = subprocess.run(
                [cmd[0], "--stdin"] + cmd[1:],
                input=text, capture_output=True, text=True,
                timeout=POST_TIMEOUT_SEC, check=True, env=env,
            )
            rewritten = proc.stdout
            for line in proc.stderr.strip().splitlines():
                log(f"  {label}: {line}")
            if not rewritten.strip():
                log(f"Post-processor {label} returned empty; using raw")
                return text, None
            log(f"Post-processed via {label}: {len(text)} → {len(rewritten)} chars")
            try:
                cleaned = STAGE_FILE.read_text().strip() or None
            except OSError:
                cleaned = None
            return rewritten, cleaned
        except subprocess.TimeoutExpired:
            log(f"Post-processor {label} timed out after {POST_TIMEOUT_SEC}s; using raw")
            notify("⚠️ Rewrite timeout — using raw transcript", "normal")
            return text, None
        except subprocess.CalledProcessError as e:
            log(f"Post-processor {label} failed (exit {e.returncode}): {e.stderr}")
            notify("⚠️ Rewrite failed — using raw transcript", "normal")
            return text, None
        except FileNotFoundError:
            log(f"Post-processor command not found: {cmd[0]}; using raw")
            notify("⚠️ Rewrite tool missing — using raw transcript", "normal")
            return text, None

    def toggle(self) -> str:
        """Toggle recording state."""
        if self.recording:
            return self.stop_recording()
        else:
            return self.start_recording()

    def toggle_mode(self) -> str:
        """Toggle between batch and streaming mode. Can be called mid-recording."""
        with self.lock:
            was_streaming = self.streaming_mode
            self.streaming_mode = not self.streaming_mode
            mode_str = "streaming" if self.streaming_mode else "batch"

            if self.recording:
                if was_streaming and not self.streaming_mode:
                    # Streaming → Batch: flush pending and current phrase.
                    # Mode switch = intentional, strip punctuation.
                    with self.seg_lock:
                        for item in self.segmenter.flush(PAUSE_PUNCTUATION_THRESHOLD + 1):
                            self.transcribe_queue.put(item)
                    # The worker finishes the queue and exits when recording stops.
                    self.audio_data = []  # Start fresh batch accumulation
                elif not was_streaming and self.streaming_mode:
                    # Batch → Streaming: transcribe accumulated audio, start streaming
                    if self.audio_data:
                        # Queue batch audio as one phrase, mode switch = intentional pause
                        self.transcribe_queue.put((self.audio_data[:], PAUSE_PUNCTUATION_THRESHOLD + 1))
                        self.audio_data = []
                    with self.seg_lock:
                        self._reset_streaming_state()
                    # Start streaming worker if not running
                    if not self.transcribe_thread or not self.transcribe_thread.is_alive():
                        self.transcribe_thread = threading.Thread(
                            target=self.streaming_transcribe_worker,
                            daemon=True
                        )
                        self.transcribe_thread.start()

        log(f"Mode changed to: {mode_str}")
        notify(f"Mode: {mode_str}", "normal")
        # Audio feedback: different sounds for each mode
        if self.streaming_mode:
            play_sound("message-new-instant")  # Brighter sound for streaming
        else:
            play_sound("audio-volume-change")  # Subtle click for batch
        return f"Mode: {mode_str}"

    def get_mode(self) -> str:
        """Get current mode."""
        return "streaming" if self.streaming_mode else "batch"

    def handle_client(self, conn):
        """Handle a client connection."""
        try:
            data = conn.recv(1024).decode().strip()
            log(f"Command: {data}")

            if data == "toggle":
                response = self.toggle()
            elif data == "pause":
                response = self.toggle_pause()
            elif data == "start":
                response = self.start_recording()
            elif data == "stop":
                response = self.stop_recording()
            elif data == "status":
                mode = self.get_mode()
                state = "Paused" if self.paused else "Recording" if self.recording else "Idle"
                remote = f", {self.remote.status()}" if self.remote is not None else ""
                response = (f"{state} ({mode} mode, "
                            f"post={self.get_batch_post_cmd()}{remote})")
            elif data == "mode":
                response = self.toggle_mode()
            elif data.startswith("post-cmd "):
                args_str = data[len("post-cmd "):]
                response = self.set_batch_post_cmd(args_str)
            elif data == "post-cmd":
                response = f"Batch post-cmd: {self.get_batch_post_cmd()}"
            elif data.startswith("set-mode "):
                target = data[len("set-mode "):].strip()
                if target not in ("batch", "streaming"):
                    response = "set-mode requires 'batch' or 'streaming'"
                else:
                    want_streaming = (target == "streaming")
                    if self.streaming_mode != want_streaming:
                        response = self.toggle_mode()
                    else:
                        response = f"Mode: {target}"
            elif data.startswith("one-shot "):
                rest = data[len("one-shot "):].strip()
                parts = rest.split(" ", 1)
                if len(parts) == 2:
                    response = self.set_one_shot(parts[0], parts[1])
                elif len(parts) == 1 and parts[0] in ("batch", "streaming"):
                    response = self.set_one_shot(parts[0], "raw")
                else:
                    response = "Usage: one-shot <batch|streaming> <post_cmd>"
            elif data == "history" or data.startswith("history "):
                arg = data[len("history"):].strip()
                n = int(arg) if arg.isdigit() else 10
                response = (format_history(self.history.recent(n))
                            if self.history else "History is disabled")
            elif data == "repaste" or data.startswith("repaste "):
                arg = data[len("repaste"):].strip()
                response = self.repaste(int(arg) if arg.isdigit() else 1)
            elif data == "quit":
                self.running = False
                response = "Shutting down"
            else:
                response = f"Unknown command: {data}"

            conn.sendall(response.encode())
        except Exception as e:
            log(f"Client error: {e}")
        finally:
            conn.close()

    def run(self):
        """Run the daemon."""
        STATE_DIR.mkdir(parents=True, exist_ok=True)

        # Clean up old socket
        SOCKET_PATH.unlink(missing_ok=True)

        # Create Unix socket
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(SOCKET_PATH))
        server.listen(1)
        server.settimeout(1.0)

        # Save PID
        with open(PID_FILE, "w") as f:
            f.write(str(os.getpid()))

        if not adopt_graphical_env():
            log(f"WARNING: {NO_DISPLAY_MESSAGE}. Will retry before each paste.")

        # No model to load: Whisper runs in dictate-server.py (LOCAL_SERVER_PORT,
        # socket-activated, so it starts on the first request).
        log(f"Whisper: local server 127.0.0.1:{LOCAL_SERVER_PORT}"
            + (f", remote via {', '.join(self.remote.ssh_hosts)}" if self.remote else ""))
        try:
            self.vad = StreamingVAD()
            log("Streaming VAD: Silero")
        except Exception as e:
            self.vad = None
            log(f"Streaming VAD unavailable ({e}); streaming mode uses the RMS gate")
        if self.history:
            pruned = self.history.prune_audio()
            log(f"History: {self.history.file}" + (f" (pruned {pruned} old audio file(s))" if pruned else ""))
        _replacement_rules.get()  # load now so a bad file shows up in the startup log

        log("Daemon ready, listening for commands")
        notify("Dictation daemon started", "low")

        def signal_handler(sig, frame):
            log("Shutdown signal received")
            self.running = False

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

        while self.running:
            try:
                conn, _ = server.accept()
                self.handle_client(conn)
            except socket.timeout:
                continue
            except Exception as e:
                if self.running:
                    log(f"Server error: {e}")

        # Cleanup
        if self.remote is not None:
            self.remote.close()
        server.close()
        SOCKET_PATH.unlink(missing_ok=True)
        PID_FILE.unlink(missing_ok=True)
        log("Daemon stopped")


def send_command(cmd: str) -> str:
    """Send command to daemon."""
    if not SOCKET_PATH.exists():
        return "Daemon not running"

    try:
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        client.connect(str(SOCKET_PATH))
        client.sendall(cmd.encode())
        chunks = []
        while True:
            chunk = client.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
        client.close()
        return b"".join(chunks).decode()
    except Exception as e:
        return f"Error: {e}"


def is_daemon_running() -> bool:
    """Check if daemon is running."""
    if not PID_FILE.exists():
        return False
    try:
        pid = int(PID_FILE.read_text().strip())
        return Path(f"/proc/{pid}").exists()
    except Exception:
        return False


def start_daemon():
    """Start the daemon in background."""
    if is_daemon_running():
        print("Daemon already running")
        return

    # Fork to background
    pid = os.fork()
    if pid > 0:
        # Parent - wait briefly then confirm
        time.sleep(0.5)
        if is_daemon_running():
            print(f"Daemon started (PID: {pid})")
        else:
            print("Failed to start daemon")
        return

    # Child - become daemon
    os.setsid()
    pid = os.fork()
    if pid > 0:
        sys.exit(0)

    # Redirect stdio BEFORE creating daemon to avoid duplicate logs
    sys.stdin = open("/dev/null")
    log_handle = open(LOG_FILE, "a", buffering=1)  # Line buffered
    sys.stdout = log_handle
    sys.stderr = log_handle
    os.dup2(log_handle.fileno(), 1)
    os.dup2(log_handle.fileno(), 2)

    daemon = DictationDaemon()
    daemon.run()


def stop_daemon():
    """Stop the daemon."""
    if not is_daemon_running():
        print("Daemon not running")
        return

    response = send_command("quit")
    print(response)


def main():
    STATE_DIR.mkdir(parents=True, exist_ok=True)

    if len(sys.argv) < 2:
        cmd = "toggle"
    else:
        cmd = sys.argv[1]

    if cmd == "start":
        start_daemon()
    elif cmd == "stop":
        stop_daemon()
    elif cmd == "toggle":
        if not is_daemon_running():
            print("Daemon not running. Start with: dictate-daemon.py start")
            sys.exit(1)
        response = send_command("toggle")
        print(response)
    elif cmd in ("mode", "pause"):
        if not is_daemon_running():
            print("Daemon not running. Start with: dictate-daemon.py start")
            sys.exit(1)
        response = send_command(cmd)
        print(response)
    elif cmd == "status":
        if is_daemon_running():
            response = send_command("status")
            print(f"Daemon running, state: {response}")
        else:
            print("Daemon not running")
    elif cmd == "post-cmd":
        if not is_daemon_running():
            print("Daemon not running. Start with: dictate-daemon.py start")
            sys.exit(1)
        if len(sys.argv) >= 3:
            rest = " ".join(sys.argv[2:])
            response = send_command(f"post-cmd {rest}")
        else:
            response = send_command("post-cmd")
        print(response)
    elif cmd == "set-mode":
        if not is_daemon_running():
            print("Daemon not running. Start with: dictate-daemon.py start")
            sys.exit(1)
        if len(sys.argv) < 3:
            print("Usage: dictate-daemon.py set-mode batch|streaming")
            sys.exit(1)
        response = send_command(f"set-mode {sys.argv[2]}")
        print(response)
    elif cmd == "one-shot":
        if not is_daemon_running():
            print("Daemon not running. Start with: dictate-daemon.py start")
            sys.exit(1)
        if len(sys.argv) < 4:
            print("Usage: dictate-daemon.py one-shot <batch|streaming> <post_cmd>")
            sys.exit(1)
        rec_mode = sys.argv[2]
        post_cmd = " ".join(sys.argv[3:])
        response = send_command(f"one-shot {rec_mode} {post_cmd}")
        print(response)
    elif cmd == "history":
        # Read the file directly so history works without the daemon.
        n = int(sys.argv[2]) if len(sys.argv) >= 3 and sys.argv[2].isdigit() else 10
        print(format_history(History(HISTORY_DIR).recent(n)))
    elif cmd == "save-edit":
        # Read the file directly so this works without the daemon.
        n = int(sys.argv[2]) if len(sys.argv) >= 3 and sys.argv[2].isdigit() else 1
        msg = save_edit(History(HISTORY_DIR), read_clipboard(), n)
        print(msg)
        notify(msg if msg.startswith("Saved") else f"⚠️ {msg}",
               "low" if msg.startswith("Saved") else "normal")
        if not msg.startswith("Saved"):
            sys.exit(1)
    elif cmd == "repaste":
        if not is_daemon_running():
            print("Daemon not running. Start with: dictate-daemon.py start")
            sys.exit(1)
        n = sys.argv[2] if len(sys.argv) >= 3 else "1"
        print(send_command(f"repaste {n}"))
    elif cmd == "devices":
        configured = parse_device_setting(os.environ.get("DICTATION_AUDIO_DEVICE", AUDIO_DEVICE))
        for i, d in enumerate(sd.query_devices()):
            if int(d.get("max_input_channels", 0)) > 0:
                print(f"{i:3}  {d['name']}")
        try:
            index, name = resolve_input_device(configured)
            print(f"\nConfigured: {configured!r} -> {name}"
                  + (f" (index {index})" if index is not None else " (system default)"))
        except AudioDeviceError as e:
            print(f"\nConfigured: {configured!r} -> {e}")
    else:
        print(f"Usage: {sys.argv[0]} "
              f"[start|stop|toggle|pause|mode|"
              f"set-mode <batch|streaming>|"
              f"one-shot <batch|streaming> <post_cmd>|"
              f"post-cmd [raw|<wrapper> [args...]]|status|"
              f"history [n]|repaste [n]|save-edit [n]|devices]")
        sys.exit(1)


if __name__ == "__main__":
    main()
