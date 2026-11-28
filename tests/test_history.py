import json
import os
import time
from datetime import datetime, timedelta

import numpy as np
import soundfile as sf

from conftest import dd


def make(tmp_path, days=7):
    return dd.History(tmp_path / "hist", audio_days=days)


class TestHistory:
    def test_record_and_recent(self, tmp_path):
        h = make(tmp_path)
        for i in range(5):
            h.record({"mode": "batch", "text": f"t{i}", "duration_s": 1.0})
        recent = h.recent(3)
        assert [e["text"] for e in recent] == ["t2", "t3", "t4"]
        assert all("ts" in e for e in recent)

    def test_audio_saved_as_flac(self, tmp_path):
        h = make(tmp_path)
        audio = (0.1 * np.sin(np.linspace(0, 100, 16000))).astype(np.float32)
        entry = h.record({"text": "x"}, audio)
        data, sr = sf.read(entry["audio"])
        assert sr == dd.SAMPLE_RATE and len(data) == len(audio)
        assert entry["audio"].endswith(".flac")

    def test_audio_disabled(self, tmp_path):
        h = make(tmp_path, days=0)
        entry = h.record({"text": "x"}, np.zeros(100, dtype=np.float32))
        assert "audio" not in entry

    def test_unicode_and_newlines_round_trip(self, tmp_path):
        h = make(tmp_path)
        h.record({"text": "- item one\n- “quoted” café"})
        assert h.recent(1)[0]["text"] == "- item one\n- “quoted” café"

    def test_corrupt_line_skipped(self, tmp_path):
        h = make(tmp_path)
        h.record({"text": "good"})
        with open(h.file, "a") as f:
            f.write("{not json\n")
        assert [e["text"] for e in h.recent(5)] == ["good"]

    def test_missing_file(self, tmp_path):
        assert make(tmp_path).recent() == []

    def test_nth_text_skips_empty_entries(self, tmp_path):
        h = make(tmp_path)
        h.record({"text": "first"})
        h.record({"text": "second"})
        h.record({"text": "", "status": "no_speech"})
        assert h.nth_text(1)["text"] == "second"
        assert h.nth_text(2)["text"] == "first"
        assert h.nth_text(3) is None
        assert h.nth_text(0) is None

    def test_prune_audio(self, tmp_path):
        h = make(tmp_path, days=7)
        h.audio_dir.mkdir(parents=True)
        old, new = h.audio_dir / "old.flac", h.audio_dir / "new.flac"
        old.write_bytes(b"x")
        new.write_bytes(b"x")
        eight_days_ago = time.time() - 8 * 86400
        os.utime(old, (eight_days_ago, eight_days_ago))
        assert h.prune_audio() == 1
        assert not old.exists() and new.exists()


class TestFormatHistory:
    def test_numbers_match_repaste_order(self, tmp_path):
        h = make(tmp_path)
        h.record({"mode": "batch", "text": "older", "duration_s": 2.0})
        h.record({"mode": "batch", "text": "", "status": "no_speech", "duration_s": 1.0})
        h.record({"mode": "streaming", "text": "newest", "duration_s": 3.0, "warnings": ["w"]})
        lines = dd.format_history(h.recent()).splitlines()
        assert lines[0].lstrip().startswith("2") and "older" in lines[0]
        assert lines[1].lstrip().startswith("-") and "[no_speech]" in lines[1]
        assert lines[2].lstrip().startswith("1") and "newest" in lines[2] and "⚠" in lines[2]

    def test_empty(self):
        assert dd.format_history([]) == "No dictation history"

    def test_long_text_truncated_single_line(self):
        line = dd.format_history([{"text": "word " * 100 + "\nnext"}], width=40)
        assert "\n" not in line and line.endswith("…")
