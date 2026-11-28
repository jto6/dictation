import numpy as np
import pytest

from conftest import dd

N = dd.VAD_FRAME_SAMPLES
FRAME_S = N / dd.SAMPLE_RATE


def frames_from(spec):
    """[(prob, count), ...] -> list of (frame, prob); each frame is filled with its index."""
    out, i = [], 0
    for prob, count in spec:
        for _ in range(count):
            out.append((np.full(N, i, dtype=np.float32), prob))
            i += 1
    return out


def run(spec, seg=None, flush=True):
    seg = seg or dd.PhraseSegmenter()
    items = []
    for frame, prob in frames_from(spec):
        items += seg.feed(frame, prob)
    if flush:
        items += seg.flush(0.0)
    return items


def first_frame_index(audio):
    return int(audio[0])


SILENCE_CLOSE = int(np.ceil(dd.SILENCE_DURATION / FRAME_S))  # frames to close a phrase


class TestPhraseSegmenter:
    def test_click_does_not_open_a_phrase(self):
        assert run([(0.0, 20), (0.9, 2), (0.0, 40)]) == []

    def test_phrase_includes_preroll(self):
        items = run([(0.0, 20), (0.9, 30), (0.0, 40)])
        assert len(items) == 1
        preroll_frames = round(dd.STREAM_PREROLL_SECONDS / FRAME_S)
        assert first_frame_index(items[0][0]) == 20 - preroll_frames

    def test_short_speech_dropped(self):
        # enough to open (start_s) but less than min_speech_s
        seg = dd.PhraseSegmenter(start_s=0.064, min_speech_s=0.3)
        assert run([(0.0, 10), (0.9, 3), (0.0, 40)], seg) == []

    def test_hysteresis_keeps_phrase_open(self):
        # 0.3 is below the opening threshold but above the hold threshold
        assert dd.STREAM_VAD_HOLD <= 0.3 < dd.STREAM_VAD_START
        items = run([(0.9, 10), (0.3, 60), (0.0, 40)])
        assert len(items) == 1
        assert len(items[0][0]) >= 70 * N

    def test_hold_level_alone_never_opens(self):
        assert run([(0.3, 100)]) == []

    def test_pause_measured_until_speech_resumes(self):
        extra = 10  # silence frames after the phrase closed
        items = run([(0.9, 20), (0.0, SILENCE_CLOSE + extra), (0.9, 20)], flush=False)
        assert len(items) == 1
        audio, pause = items[0]
        # resumption needs start_s of speech before the pending phrase is released
        start_frames = round(dd.STREAM_START_SECONDS / FRAME_S)
        assert pause == pytest.approx((extra + start_frames) * FRAME_S)
        assert pause < dd.PAUSE_PUNCTUATION_THRESHOLD

    def test_long_pause_released_without_more_speech(self):
        max_pause_frames = round(dd.PAUSE_PUNCTUATION_THRESHOLD / FRAME_S)
        items = run([(0.9, 20), (0.0, SILENCE_CLOSE + max_pause_frames + 5)], flush=False)
        assert len(items) == 1
        assert items[0][1] == pytest.approx(max_pause_frames * FRAME_S)

    def test_phrases_do_not_overlap_or_lose_frames(self):
        items = run([(0.0, 5), (0.9, 20), (0.0, 30), (0.9, 20), (0.0, 30)])
        assert len(items) == 2
        a_last = int(items[0][0][-1])
        b_first = first_frame_index(items[1][0])
        assert b_first > a_last

    def test_flush_releases_pending_and_open_with_given_pause(self):
        seg = dd.PhraseSegmenter()
        items = []
        for frame, prob in frames_from([(0.9, 20), (0.0, SILENCE_CLOSE), (0.9, 5)]):
            items += seg.feed(frame, prob)
        # pending phrase was released on resume; the new one is still open
        assert len(items) == 1 and seg.in_phrase
        flushed = seg.flush(2.5)
        assert len(flushed) == 1 and flushed[0][1] == 2.5
        assert not seg.in_phrase


class TestReframer:
    def test_variable_blocks_to_fixed_frames(self):
        rf = dd.Reframer(512)
        data = np.arange(2000, dtype=np.float32)
        frames = rf.push(data[:300]) + rf.push(data[300:1100]) + rf.push(data[1100:])
        assert [len(f) for f in frames] == [512, 512, 512]
        assert np.array_equal(np.concatenate(frames), data[:1536])
        assert np.array_equal(rf.remainder(), data[1536:])


@pytest.fixture(scope="module")
def batch_model():
    from faster_whisper.vad import get_vad_model
    return get_vad_model()


class TestStreamingVAD:
    def test_frame_by_frame_matches_batch(self, batch_model):
        rng = np.random.default_rng(0)
        t = np.arange(N * 60) / dd.SAMPLE_RATE
        audio = (0.2 * np.sin(2 * np.pi * 180 * t) * (1 + np.sin(2 * np.pi * 3 * t))
                 + 0.02 * rng.standard_normal(len(t))).astype(np.float32)
        batch = batch_model(audio).reshape(-1)
        vad = dd.StreamingVAD(batch_model)
        streamed = np.array([vad(audio[i:i + N]) for i in range(0, len(audio), N)])
        assert np.allclose(streamed, batch, atol=1e-5)

    def test_reset_restores_initial_state(self, batch_model):
        vad = dd.StreamingVAD(batch_model)
        frame = (0.1 * np.random.default_rng(1).standard_normal(N)).astype(np.float32)
        first = vad(frame)
        vad(frame)
        vad.reset()
        assert vad(frame) == pytest.approx(first)

    def test_digital_silence_is_not_speech(self, batch_model):
        vad = dd.StreamingVAD(batch_model)
        probs = [vad(np.zeros(N, dtype=np.float32)) for _ in range(30)]
        assert max(probs) < dd.STREAM_VAD_HOLD
