import numpy as np

from conftest import dd

SR = dd.SAMPLE_RATE


def tone(seconds, amp=0.3, freq=220.0):
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def silence(seconds):
    return np.zeros(int(seconds * SR), dtype=np.float32)


class TestNormalize:
    def test_quiet_audio_scaled_to_target(self):
        out, gain = dd.normalize_audio(tone(1, amp=0.038))
        assert gain > 1
        assert np.isclose(np.max(np.abs(out)), dd.NORMALIZE_TARGET, atol=1e-3)

    def test_loud_audio_untouched(self):
        audio = tone(1, amp=0.5)
        out, gain = dd.normalize_audio(audio)
        assert gain == 1.0 and out is audio

    def test_digital_silence_untouched(self):
        out, gain = dd.normalize_audio(silence(1))
        assert gain == 1.0


class TestCompressSilence:
    def test_normal_pauses_untouched(self):
        audio = np.concatenate([tone(1), silence(3), tone(1)])
        out, removed, events, _ = dd.compress_silence(audio)
        assert removed == 0 and events == [] and len(out) == len(audio)

    def test_long_gap_collapsed_to_keep(self):
        gap = dd.LONG_PAUSE_TRIGGER + 4
        audio = np.concatenate([tone(1), silence(gap), tone(1)])
        out, removed, events, _ = dd.compress_silence(audio)
        assert len(events) == 1
        assert np.isclose(removed, gap - dd.LONG_PAUSE_KEEP, atol=0.05)
        # speech on both sides survives intact
        assert np.allclose(out[:SR], audio[:SR])
        assert np.allclose(out[-SR:], audio[-SR:])

    def test_quiet_speech_not_classified_as_silence(self):
        # adaptive cutoff: a quiet (but real) signal must not be collapsed
        audio = np.concatenate([tone(5, amp=0.004), silence(1), tone(5, amp=0.004)])
        _, removed, _, _ = dd.compress_silence(audio)
        assert removed == 0
