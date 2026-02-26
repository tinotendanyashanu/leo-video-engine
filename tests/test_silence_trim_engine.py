"""
Tests for engine.timing.silence_trim_engine — SilenceTrimEngine v1.

Run with:
    python -m pytest tests/test_silence_trim_engine.py -v
"""

import pytest

from engine.timing.timestamp_core import TimestampCore
from engine.timing.silence_trim_engine import SilenceTrimEngine

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def base_data():
    return [
        {"word": "Hello", "start": 0.0, "end": 1.0},
        {"word": "world", "start": 1.5, "end": 2.0},
        {"word": "this", "start": 2.2, "end": 2.5},
        {"word": "is", "start": 3.5, "end": 4.0},
        {"word": "Leo", "start": 4.2, "end": 5.0},
    ]

@pytest.fixture
def core(base_data):
    return TimestampCore(base_data)


# ---------------------------------------------------------------------------
# Silence Detection logic
# ---------------------------------------------------------------------------

class TestSilenceDetection:
    def test_detect_silences(self, core):
        engine = SilenceTrimEngine(core, silence_threshold=0.4)
        assert len(engine.silences) == 2
        
        # 1.0 to 1.5 is 0.5s > 0.4s
        assert engine.silences[0]["duration"] == pytest.approx(0.5)
        # 2.5 to 3.5 is 1.0s > 0.4s
        assert engine.silences[1]["duration"] == pytest.approx(1.0)

    def test_no_silences(self):
        data = [
            {"word": "a", "start": 0.0, "end": 1.0},
            {"word": "b", "start": 1.1, "end": 2.0}
        ]
        c = TimestampCore(data)
        engine = SilenceTrimEngine(c, silence_threshold=0.5)
        assert len(engine.silences) == 0

    def test_ignore_tiny_gaps(self, core):
        # With threshold 0.6, the 0.5s gap is ignored.
        engine = SilenceTrimEngine(core, silence_threshold=0.6)
        assert len(engine.silences) == 1
        assert engine.silences[0]["duration"] == pytest.approx(1.0)

    def test_single_silence(self, core):
        # 0.4 to 0.6 threshold isolates just the 1.0s gap or 0.5s gap based on exact value.
        engine = SilenceTrimEngine(core, silence_threshold=0.5)
        # 1.0 -> 1.5 is 0.5s (included since threshold=0.5)
        # 2.5 -> 3.5 is 1.0s
        assert len(engine.silences) == 2

    def test_all_silences_filtered(self, core):
        engine = SilenceTrimEngine(core, silence_threshold=2.0)
        assert len(engine.silences) == 0

    def test_multiple_consecutive_silences(self):
        # Though TimestampCore detect_silences groups gaps into single silences,
        data = [
            {"word": "a", "start": 0.0, "end": 1.0},
            {"word": "b", "start": 2.0, "end": 3.0},
            {"word": "c", "start": 4.0, "end": 5.0}
        ]
        c = TimestampCore(data)
        engine = SilenceTrimEngine(c, silence_threshold=0.5)
        assert len(engine.silences) == 2
        assert engine.silences[0]["duration"] == pytest.approx(1.0)
        assert engine.silences[1]["duration"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Timeline Building
# ---------------------------------------------------------------------------

class TestTimelineBuilding:
    def test_initial_timeline_structure(self, core):
        engine = SilenceTrimEngine(core, silence_threshold=0.4, min_keep_duration=0.0, min_cut_duration=0.0)
        t = engine.timeline
        assert len(t) == 5
        assert t[0]["type"] == "keep"
        assert t[0]["start"] == pytest.approx(0.0)
        assert t[0]["end"] == pytest.approx(1.0)
        
        assert t[1]["type"] == "cut"
        assert t[1]["start"] == pytest.approx(1.0)
        assert t[1]["end"] == pytest.approx(1.5)
        
        assert t[2]["type"] == "keep"
        assert t[2]["start"] == pytest.approx(1.5)
        assert t[2]["end"] == pytest.approx(2.5)
        
        assert t[3]["type"] == "cut"
        assert t[3]["start"] == pytest.approx(2.5)
        assert t[3]["end"] == pytest.approx(3.5)
        
        assert t[4]["type"] == "keep"
        assert t[4]["start"] == pytest.approx(3.5)
        assert t[4]["end"] == pytest.approx(5.0)

    def test_timeline_continuity(self, core):
        engine = SilenceTrimEngine(core, silence_threshold=0.1, min_keep_duration=0.0, min_cut_duration=0.0)
        t = engine.timeline
        for i in range(1, len(t)):
            assert t[i]["start"] == pytest.approx(t[i-1]["end"])

    def test_single_word_timeline(self):
        data = [{"word": "Hi", "start": 0.0, "end": 1.0}]
        c = TimestampCore(data)
        engine = SilenceTrimEngine(c)
        assert len(engine.timeline) == 1
        assert engine.timeline[0]["type"] == "keep"
        assert engine.timeline[0]["start"] == pytest.approx(0.0)
        assert engine.timeline[0]["end"] == pytest.approx(1.0)

    def test_two_words_no_silence(self):
        data = [
            {"word": "Hello", "start": 0.0, "end": 1.0},
            {"word": "World", "start": 1.1, "end": 2.0}
        ]
        c = TimestampCore(data)
        engine = SilenceTrimEngine(c, silence_threshold=0.5)
        # Should be a single continuous keep
        assert len(engine.timeline) == 1
        assert engine.timeline[0]["type"] == "keep"
        assert engine.timeline[0]["end"] == pytest.approx(2.0)

    def test_timeline_starts_at_zero(self, core):
        engine = SilenceTrimEngine(core)
        assert engine.timeline[0]["start"] == pytest.approx(0.0)

    def test_timeline_ends_at_total_duration(self, core):
        engine = SilenceTrimEngine(core)
        expected_duration = core.words[-1]["end"]
        assert engine.timeline[-1]["end"] == pytest.approx(expected_duration)


# ---------------------------------------------------------------------------
# Edge Cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_silence_at_start(self):
        data = [
            {"word": "hello", "start": 2.0, "end": 3.0}
        ]
        c = TimestampCore(data)
        # Assuming our pipeline creates keep from 0 to word end.
        # But wait, silence is between words, so gap before first word is NOT "silence" by TimestampCore.
        # It's an initial delay. Does Timeline constructor handle this?
        # Well, TimestampCore.detect_silences() only checks between words!
        # So "0 to 2.0" is not a silence returned by detect_silences.
        # The timeline will be `keep` from 0.0 to 3.0. Let's verify this behavior.
        engine = SilenceTrimEngine(c)
        assert len(engine.timeline) == 1
        assert engine.timeline[0]["type"] == "keep"
        assert engine.timeline[0]["start"] == pytest.approx(0.0)
        assert engine.timeline[0]["end"] == pytest.approx(3.0)

    def test_empty_core(self):
        # Empty list is not allowed by TimestampCore, so we don't test it here.
        pass

    def test_all_silence_but_no_words_fails(self):
        pass # Not allowed by core


# ---------------------------------------------------------------------------
# Merge Logic
# ---------------------------------------------------------------------------

class TestMergeLogic:
    def test_merge_tiny_keep(self):
        data = [
            {"word": "A", "start": 0.0, "end": 1.0},
            {"word": "B", "start": 2.0, "end": 2.1}, # 0.1s word
            {"word": "C", "start": 3.1, "end": 4.0}
        ]
        c = TimestampCore(data)
        # Unmerged Timeline:
        # Keep 0-1, Cut 1-2, Keep 2-2.1, Cut 2.1-3.1, Keep 3.1-4
        # min_keep 0.2 means "Keep 2-2.1" -> Cut -> merge with cuts!
        engine = SilenceTrimEngine(c, silence_threshold=0.5, min_keep_duration=0.2, min_cut_duration=0.1)
        
        t = engine.timeline
        # Result should be: Keep 0-1.0, Cut 1.0-3.1, Keep 3.1-4.0
        assert len(t) == 3
        assert t[0]["type"] == "keep"
        assert t[0]["end"] == pytest.approx(1.0)
        assert t[1]["type"] == "cut"
        assert t[1]["start"] == pytest.approx(1.0)
        assert t[1]["end"] == pytest.approx(3.1)
        assert t[2]["type"] == "keep"
        assert t[2]["start"] == pytest.approx(3.1)

    def test_merge_tiny_cut(self):
        data = [
            {"word": "A", "start": 0.0, "end": 1.0},
            {"word": "B", "start": 1.2, "end": 2.0}, # 0.2s silence
        ]
        c = TimestampCore(data)
        # Unmerged: Keep 0-1.0, Cut 1.0-1.2, Keep 1.2-2.0
        # If min_cut is 0.5, the 0.2s cut becomes a Keep! Result: Keep 0-2.0
        engine = SilenceTrimEngine(c, silence_threshold=0.1, min_cut_duration=0.5)
        
        t = engine.timeline
        assert len(t) == 1
        assert t[0]["type"] == "keep"
        assert t[0]["start"] == pytest.approx(0.0)
        assert t[0]["end"] == pytest.approx(2.0)

    def test_no_zero_length_segments(self):
        data = [
            {"word": "A", "start": 0.0, "end": 1.0},
            {"word": "B", "start": 1.0, "end": 2.0},
        ]
        c = TimestampCore(data)
        engine = SilenceTrimEngine(c, silence_threshold=0.1)
        for s in engine.timeline:
            assert s["duration"] > 0

    def test_merge_adjacent_same_type(self):
        # Simulated scenario: multiple tiny keeps get converted to cuts, resulting in consecutive cuts
        data = [
            {"word": "A", "start": 0.0, "end": 1.0},
            {"word": "B", "start": 2.0, "end": 2.1}, # 0.1s word => will turn cut
            {"word": "C", "start": 3.1, "end": 3.2}, # 0.1s word => will turn cut
            {"word": "D", "start": 4.2, "end": 5.0}
        ]
        c = TimestampCore(data)
        engine = SilenceTrimEngine(c, silence_threshold=0.5, min_keep_duration=0.2)
        # Result should merge the middle cuts into a single large cut
        # Should be: Keep 0-1.0, Cut 1.0-4.2, Keep 4.2-5.0
        assert len(engine.timeline) == 3
        assert engine.timeline[0]["type"] == "keep"
        assert engine.timeline[1]["type"] == "cut"
        assert engine.timeline[1]["start"] == pytest.approx(1.0)
        assert engine.timeline[1]["end"] == pytest.approx(4.2)
        assert engine.timeline[2]["type"] == "keep"

    def test_all_converted_to_keep(self):
        # Multiple tiny cuts should all merge into one giant keep
        data = [
            {"word": "A", "start": 0.0, "end": 1.0}, # gap of 0.2
            {"word": "B", "start": 1.2, "end": 2.2}, # gap of 0.2
            {"word": "C", "start": 2.4, "end": 3.4}
        ]
        c = TimestampCore(data)
        engine = SilenceTrimEngine(c, silence_threshold=0.1, min_cut_duration=0.5)
        # Turns cuts into keeps, then merges adjacent keeps -> one big keep -> 0 to 3.4
        assert len(engine.timeline) == 1
        assert engine.timeline[0]["type"] == "keep"
        assert engine.timeline[0]["start"] == pytest.approx(0.0)
        assert engine.timeline[0]["end"] == pytest.approx(3.4)


# ---------------------------------------------------------------------------
# Trimmed Segments
# ---------------------------------------------------------------------------

class TestTrimmedSegments:
    def test_trimmed_extraction(self, core):
        # Unmerged:
        # K 0-1.0, C 1.0-1.5, K 1.5-2.5, C 2.5-3.5, K 3.5-5.0
        engine = SilenceTrimEngine(core, silence_threshold=0.4, min_keep_duration=0.0, min_cut_duration=0.0)
        
        segs = engine.trimmed_segments
        assert len(segs) == 3
        assert segs[0] == {"start": 0.0, "end": 1.0}
        assert segs[1] == {"start": 1.5, "end": 2.5}
        assert segs[2] == {"start": 3.5, "end": 5.0}


# ---------------------------------------------------------------------------
# FFmpeg Generation
# ---------------------------------------------------------------------------

class TestFFmpegGeneration:
    def test_ffmpeg_string_format(self, core):
        engine = SilenceTrimEngine(core, silence_threshold=0.4, min_keep_duration=0.0, min_cut_duration=0.0)
        cmd = engine.generate_ffmpeg_filter()
        assert "trim=start=0.0:end=1.0" in cmd
        assert "atrim=start=0.0:end=1.0" in cmd
        assert "trim=start=1.5:end=2.5" in cmd
        assert "trim=start=3.5:end=5.0" in cmd
        
        assert "[v0][a0][v1][a1][v2][a2]concat=n=3:v=1:a=1[outv][outa]" in cmd

    def test_ffmpeg_empty(self):
        # Empty timeline is not possible with valid words, but say it was all cuts...
        pass


# ---------------------------------------------------------------------------
# Summary Stats
# ---------------------------------------------------------------------------

class TestSummary:
    def test_stats_accuracy(self, core):
        engine = SilenceTrimEngine(core, silence_threshold=0.4, min_keep_duration=0.0, min_cut_duration=0.0)
        summary = engine.summary()
        
        assert summary["original_duration"] == pytest.approx(5.0)
        assert summary["cut_duration"] == pytest.approx(1.5)  # 0.5 + 1.0
        assert summary["trimmed_duration"] == pytest.approx(3.5)
        assert summary["num_cuts"] == 2
        assert summary["compression_ratio"] == pytest.approx(0.7)


# ---------------------------------------------------------------------------
# Quality Constraints
# ---------------------------------------------------------------------------

class TestQualityConstraints:
    def test_no_overlapping_segments(self, core):
        engine = SilenceTrimEngine(core, silence_threshold=0.1)
        t = engine.timeline
        for i in range(1, len(t)):
            assert t[i]["start"] >= t[i-1]["end"]

    def test_no_negative_durations(self, core):
        engine = SilenceTrimEngine(core, silence_threshold=0.1)
        t = engine.timeline
        for s in t:
            assert s["duration"] >= 0
            
    def test_precision(self, core):
        engine = SilenceTrimEngine(core, silence_threshold=0.1)
        for s in engine.timeline:
            assert round(s["start"], 4) == s["start"]
            assert round(s["end"], 4) == s["end"]
            assert round(s["duration"], 4) == s["duration"]
