from types import SimpleNamespace as Seg

from conftest import dd


class TestHallucinations:
    def test_strips_trailing_thanks(self):
        assert dd.strip_hallucinations("Deploy the build. Thanks for watching!") == "Deploy the build."

    def test_strips_repeatedly_and_dangling_conjunction(self):
        assert dd.strip_hallucinations("Ship it and thank you. Bye.") == "Ship it"

    def test_keeps_mid_sentence_thank_you(self):
        text = "Thank you for the review, I will fix the tests"
        assert dd.strip_hallucinations(text) == text


class TestSegmentOverlaps:
    def test_removes_repeated_prefix(self):
        out = dd.remove_segment_overlaps(["we need to fix the parser", "fix the parser before release"])
        assert out == ["we need to fix the parser", "before release"]

    def test_removes_full_duplicate(self):
        out = dd.remove_segment_overlaps(["run the tests now.", "the tests now."])
        assert out == ["run the tests now.", ""]

    def test_short_overlap_kept(self):
        # overlaps of <3 words are coincidence, not a decoder repeat
        out = dd.remove_segment_overlaps(["open the", "the door"])
        assert out == ["open the", "the door"]


class TestTrailingFilters:
    def test_high_nsp_tail_dropped(self):
        segs = [Seg(text=" Real sentence.", start=0, end=3, no_speech_prob=0.1),
                Seg(text=" Thanks.", start=3, end=4, no_speech_prob=0.9)]
        assert dd.drop_trailing_high_nsp(segs) == segs[:1]

    def test_high_nsp_kept_after_unfinished_sentence(self):
        segs = [Seg(text=" and then we", start=0, end=3, no_speech_prob=0.1),
                Seg(text=" deploy.", start=3, end=4, no_speech_prob=0.9)]
        assert dd.drop_trailing_high_nsp(segs) == segs

    def test_long_high_nsp_segment_kept(self):
        segs = [Seg(text=" One.", start=0, end=1, no_speech_prob=0.1),
                Seg(text=" long real speech", start=1, end=5, no_speech_prob=0.9)]
        assert dd.drop_trailing_high_nsp(segs) == segs

    def test_single_segment_never_dropped(self):
        segs = [Seg(text=" Thanks.", start=0, end=1, no_speech_prob=0.99)]
        assert dd.drop_trailing_high_nsp(segs) == segs

    def test_echo_dropped(self):
        segs = [Seg(text=" meet on the fourth floor at noon", start=0, end=4),
                Seg(text=" floor at noon", start=4, end=5)]
        assert dd.drop_trailing_echo(segs) == segs[:1]

    def test_distinct_tail_kept(self):
        segs = [Seg(text=" meet on the fourth floor", start=0, end=4),
                Seg(text=" bring the slides", start=4, end=5)]
        assert dd.drop_trailing_echo(segs) == segs


class TestSmallHelpers:
    def test_trailing_ellipsis_and_punct(self):
        assert dd.strip_trailing_ellipsis("wait...") == "wait"
        assert dd.strip_trailing_punctuation("done.") == "done"

    def test_normalize_whitespace_collapses_spaces_only(self):
        # newlines are preserved: post-processors (bulletize) emit them on purpose
        assert dd.normalize_whitespace("a   b\n\nc") == "a b\n\nc"

    def test_to_ascii_folds_typographic_punctuation(self):
        assert dd.to_ascii("it’s “done”") == "it's \"done\""
        assert all(ord(c) < 128 for c in dd.to_ascii("café — naïve"))


class TestYdotoolCombo:
    def test_keycode_syntax(self, monkeypatch):
        monkeypatch.setattr(dd, "_ydotool_syntax", "keycode")
        assert dd._ydotool_combo("ctrl", "v") == ["ydotool", "key", "29:1", "47:1", "47:0", "29:0"]

    def test_name_syntax(self, monkeypatch):
        monkeypatch.setattr(dd, "_ydotool_syntax", "name")
        assert dd._ydotool_combo("ctrl", "shift", "v") == ["ydotool", "key", "ctrl+shift+v"]
