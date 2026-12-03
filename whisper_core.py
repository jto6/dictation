"""Whisper model loading and the remote transcription protocol.

Shared by the dictation daemon (dictate-daemon.py), which loads a model on the
machine it runs on, and the transcription server (dictate-server.py), which
loads one on Study25's GPU and answers the daemon over an SSH tunnel. Keeping
both on the same code means the tuning documented in CLAUDE.md (compute type,
CUDA fallback chain) behaves identically whichever machine runs the model.

Functions take a `log` callable so each program logs in its own format.
"""

import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000

# Bump when the request or response format changes. The daemon only uses a
# server whose /health reports the same version, and transcribes locally
# otherwise, so a laptop and server on different commits never mis-parse.
PROTOCOL_VERSION = 1

# model.transcribe() options a client may send. Anything else is refused, so
# the server's surface stays what the daemon actually uses.
ALLOWED_OPTIONS = {
    "beam_size", "language", "vad_filter", "vad_parameters", "initial_prompt",
    "condition_on_previous_text", "repetition_penalty", "no_repeat_ngram_size",
    "word_timestamps", "hallucination_silence_threshold",
}


def get_gpu_vram_mb():
    """Get total and available GPU VRAM in MB using nvidia-smi.

    Returns:
        tuple: (total_mb, available_mb) - both 0 if query fails
    """
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            # Get first GPU's VRAM (format: "total, free")
            parts = result.stdout.strip().split('\n')[0].split(',')
            total = int(parts[0].strip())
            free = int(parts[1].strip())
            return total, free
    except Exception:
        pass
    return 0, 0


# Model hierarchy from largest to smallest (for fallback)
MODEL_HIERARCHY = ["large-v3", "medium.en", "small.en", "base.en", "tiny.en"]

# Approximate VRAM requirements in MB (float16)
MODEL_VRAM_REQUIREMENTS = {
    "large-v3": 5000,   # ~5GB
    "medium.en": 2500,  # ~2.5GB
    "small.en": 1500,   # ~1.5GB
    "base.en": 1000,    # ~1GB
    "tiny.en": 500,     # ~0.5GB
}


def select_model_for_vram(vram_mb: int, device: str) -> str:
    """Select the best Whisper model based on available VRAM.

    Prefers English-only (.en) models since they're optimized for English
    and more VRAM-efficient. The multilingual large-v3 is only ~15% better
    than medium.en for English, but uses 2x the VRAM - not worth it unless
    VRAM is truly abundant.

    Approximate VRAM usage (float16):
    - large-v3:  ~5GB  (1550M params, multilingual)
    - medium.en: ~2.5GB (769M params, English-optimized)
    - small.en:  ~1.5GB (244M params, English-optimized)
    - base.en:   ~1GB   (74M params, English-optimized)

    English Word Error Rate (lower is better):
    - large-v3:  ~2.5%
    - medium.en: ~2.9%
    - small.en:  ~3.4%
    - base.en:   ~4.3%
    """
    if device == "cpu":
        # For CPU, use base.en as default (good balance of speed/quality)
        return "base.en"

    # Thresholds based on available VRAM with ~1.5x headroom for inference buffers
    # Model requirements: large-v3 ~5GB, medium.en ~2.5GB, small.en ~1.5GB, base.en ~1GB
    if vram_mb >= 13000:   # 13GB+: only try if VRAM is excessive! large-v3 (5GB + headroom)
        return "large-v3"
    elif vram_mb >= 4000:  # 4GB+: medium.en (2.5GB + headroom)
        return "medium.en"
    elif vram_mb >= 2500:  # 2.5GB+: small.en (1.5GB + headroom)
        return "small.en"
    elif vram_mb >= 1500:  # 1.5GB+: base.en (1GB + headroom)
        return "base.en"
    else:
        return "tiny.en"


def get_model_fallback_chain(starting_model: str) -> list:
    """Get list of models to try, starting from given model down to smallest.

    Returns models from starting_model down through the hierarchy,
    allowing graceful degradation when VRAM is tight.
    """
    try:
        start_idx = MODEL_HIERARCHY.index(starting_model)
        return MODEL_HIERARCHY[start_idx:]
    except ValueError:
        # Unknown model, just return it alone
        return [starting_model]


def detect_best_config(device: str, compute_type: str, model_size: str, log=print):
    """Resolve "auto" device, compute type and model size to concrete values."""
    import ctranslate2

    # Determine device
    if device == "auto":
        if ctranslate2.get_cuda_device_count() > 0:
            device = "cuda"
            log("CUDA detected")
        else:
            device = "cpu"
            log("No CUDA, using CPU")

    # Determine compute type
    if compute_type == "auto":
        if device == "cpu":
            compute_type = "int8"  # Best for CPU
        else:
            # For CUDA, prefer int8_float16: same speed as float16 but more
            # robust beam-search decisions. Observed float16 (and even float32)
            # silently dropping a phrase around a pause that int8_float16 keeps.
            compute_type = "int8_float16"

    # Determine model size based on available VRAM (not total)
    if model_size == "auto":
        total_vram, available_vram = get_gpu_vram_mb()
        if total_vram > 0:
            log(f"GPU VRAM: {available_vram} MB available / {total_vram} MB total")
        # Use available VRAM for model selection, not total
        model_size = select_model_for_vram(available_vram, device)
        log(f"Auto-selected model: {model_size}")

    return device, compute_type, model_size


def validate_model(model, device, compute_type, scratch_dir: Path, log=print):
    """Quick validation that model produces sensible output."""
    if device == "cpu":
        return True  # CPU always works

    # Generate 1 second of silence and transcribe
    # A working model should return empty or near-empty result quickly
    silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
    temp_file = Path(scratch_dir) / "validation.wav"

    try:
        sf.write(str(temp_file), silence, SAMPLE_RATE)

        # Warm-up pass: CUDA/cuDNN compiles optimized kernels on first run,
        # which can take several seconds. Run once untimed to trigger JIT
        # compilation before the actual validation.
        log(f"Warming up {device}/{compute_type}...")
        list(model.transcribe(str(temp_file), language="en", vad_filter=False)[0])

        # Now run the timed validation
        start = time.time()
        segments, _ = model.transcribe(str(temp_file), language="en", vad_filter=False)
        result = " ".join(seg.text for seg in segments).strip()
        elapsed = time.time() - start

        # Validation criteria:
        # - Should complete in reasonable time (< 5s for 1s of audio)
        # - Result should be short (silence shouldn't produce long text)
        if elapsed > 5.0:
            log(f"Validation failed: too slow ({elapsed:.1f}s)")
            return False
        if len(result) > 50:
            log(f"Validation failed: garbage output ({len(result)} chars)")
            return False

        log(f"Validation passed ({elapsed:.2f}s)")
        return True
    except Exception as e:
        log(f"Validation failed: {e}")
        return False
    finally:
        temp_file.unlink(missing_ok=True)


def load_whisper_model(model_size: str, device: str, compute_type: str,
                       scratch_dir: Path, log=print):
    """Load a Whisper model with auto-detection and fallback.

    Returns (model, description), e.g. (model, "medium.en cuda/int8_float16").

    Fallback strategy:
    1. Start with model selected based on available VRAM
    2. Try int8_float16, float16, then float32 for that model on CUDA
    3. If loading fails with OOM, try the next smaller model on CUDA
    4. Repeat until the smallest model is tried
    5. Only fall back to CPU as last resort
    """
    from faster_whisper import WhisperModel

    start = time.time()

    device, compute_type, model_size = detect_best_config(device, compute_type, model_size, log)
    log(f"Loading Whisper model '{model_size}'...")

    if device == "cuda":
        # Build fallback chain: try progressively smaller models on GPU
        # before falling back to CPU
        model_chain = get_model_fallback_chain(model_size)

        for model_name in model_chain:
            # int8_float16 first (same speed as float16, fewer dropped words),
            # then float16, then float32 as compatibility fallbacks.
            for ct in ["int8_float16", "float16", "float32"]:
                try:
                    log(f"Trying {model_name} on cuda/{ct}...")
                    model = WhisperModel(model_name, device="cuda", compute_type=ct)

                    if validate_model(model, "cuda", ct, scratch_dir, log):
                        log(f"Model loaded in {time.time() - start:.2f}s (model={model_name}, device=cuda, compute={ct})")
                        return model, f"{model_name} cuda/{ct}"
                    else:
                        log(f"Config cuda/{ct} failed validation, trying next...")
                except Exception as e:
                    error_msg = str(e).lower()
                    if "out of memory" in error_msg or "oom" in error_msg:
                        log(f"CUDA OOM with {model_name}/{ct}, trying smaller model...")
                        break  # Skip float32, go straight to smaller model
                    log(f"Failed to load {model_name} with cuda/{ct}: {e}")
                    continue

        # All CUDA attempts failed, fall back to CPU
        log("All CUDA configurations failed, falling back to CPU...")
        try:
            # Use base.en for CPU (good speed/quality balance)
            model = WhisperModel("base.en", device="cpu", compute_type="int8")
            if validate_model(model, "cpu", "int8", scratch_dir, log):
                log(f"Model loaded in {time.time() - start:.2f}s (model=base.en, device=cpu, compute=int8)")
                return model, "base.en cpu/int8"
        except Exception as e:
            log(f"CPU fallback failed: {e}")
    else:
        # CPU mode - just try the requested configuration
        try:
            model = WhisperModel(model_size, device=device, compute_type=compute_type)
            if validate_model(model, device, compute_type, scratch_dir, log):
                log(f"Model loaded in {time.time() - start:.2f}s (model={model_size}, device={device}, compute={compute_type})")
                return model, f"{model_size} {device}/{compute_type}"
        except Exception as e:
            log(f"Failed to load model: {e}")

    raise RuntimeError("Could not load model with any configuration")


def transcribe_with_cpu_fallback(model, model_size: str, audio_file, log=print, **kwargs):
    """Run model.transcribe, retrying on CPU if CUDA runs out of memory.

    Returns (segments as a list, info).
    """
    try:
        segments, info = model.transcribe(str(audio_file), **kwargs)
        return list(segments), info
    except Exception as e:
        if "out of memory" not in str(e).lower():
            raise
        log("CUDA OOM during transcription, retrying on CPU...")
        from faster_whisper import WhisperModel
        cpu_model = WhisperModel(model_size, device="cpu", compute_type="int8")
        segments, info = cpu_model.transcribe(str(audio_file), **kwargs)
        return list(segments), info


# --- Remote protocol ---------------------------------------------------------
#
# POST /transcribe
#   body: one line of JSON {"options": {...}, "format": "flac"}, a newline,
#         then the audio file bytes. json.dumps never emits a raw newline, so
#         the first b"\n" always ends the header.
#   200:  {"segments": [...], "model": "...", "elapsed": seconds}
#   4xx/5xx: {"error": "..."}
# GET /health
#   200:  {"protocol": PROTOCOL_VERSION, "model": "...", "hostname": "..."}


def encode_request(options: dict, audio_bytes: bytes, fmt: str = "flac") -> bytes:
    """Build a /transcribe request body."""
    bad = set(options) - ALLOWED_OPTIONS
    if bad:
        raise ValueError(f"unsupported transcribe options: {sorted(bad)}")
    header = json.dumps({"options": options, "format": fmt})
    return header.encode() + b"\n" + audio_bytes


def decode_request(body: bytes) -> tuple[dict, bytes, str]:
    """Split a /transcribe body into (options, audio bytes, format). Raises ValueError."""
    header, sep, audio = body.partition(b"\n")
    if not sep:
        raise ValueError("missing header line")
    meta = json.loads(header)
    options = meta.get("options", {})
    if not isinstance(options, dict):
        raise ValueError("options must be an object")
    bad = set(options) - ALLOWED_OPTIONS
    if bad:
        raise ValueError(f"unsupported transcribe options: {sorted(bad)}")
    fmt = meta.get("format", "flac")
    if fmt not in ("flac", "wav"):
        raise ValueError(f"unsupported audio format: {fmt}")
    if not audio:
        raise ValueError("no audio")
    return options, audio, fmt


def segments_to_json(segments) -> list:
    """The segment and word fields the daemon reads, as plain data."""
    out = []
    for seg in segments:
        words = getattr(seg, "words", None) or []
        out.append({
            "text": seg.text,
            "start": seg.start,
            "end": seg.end,
            "no_speech_prob": getattr(seg, "no_speech_prob", None),
            "avg_logprob": getattr(seg, "avg_logprob", None),
            "words": [{"word": w.word, "start": w.start, "end": w.end,
                       "probability": getattr(w, "probability", None)} for w in words],
        })
    return out


def segments_from_json(data: list) -> list:
    """Rebuild segment objects with the attributes faster-whisper's have."""
    segments = []
    for s in data:
        words = [SimpleNamespace(**w) for w in s.get("words") or []]
        segments.append(SimpleNamespace(
            text=s["text"], start=s["start"], end=s["end"],
            no_speech_prob=s.get("no_speech_prob"),
            avg_logprob=s.get("avg_logprob"),
            words=words,
        ))
    return segments
