"""
Tests for engine.scenes.subtitle_scene — SubtitleScene v1.

Run with:
    python -m pytest tests/test_subtitle_scene.py -v
"""

import pytest

from engine.scenes.subtitle_scene import (
    SubtitleScene,
    group_subtitles,
    compute_block_layout,
    _SILENCE_THRESHOLD,
    _ACTIVE_COLOR,
    _INACTIVE_COLOR,
    _FADE_DURATION,
)
from engine.timing.timestamp_core import TimestampCore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

TIMESTAMPS_WITH_SILENCE = [
    {"word": "AI", "start": 0.0, "end": 0.4},
    {"word": "doesn't", "start": 0.4, "end": 0.8},
    {"word": "replace", "start": 0.8, "end": 1.2},
    {"word": "creativity.", "start": 1.2, "end": 1.8},
    # 0.8s silence gap here
    {"word": "It", "start": 2.6, "end": 2.8},
    {"word": "amplifies", "start": 2.8, "end": 3.4},
    {"word": "it.", "start": 3.4, "end": 3.6},
]

TIMESTAMPS_TIGHT = [
    {"word": "Build", "start": 0.0, "end": 0.3},
    {"word": "fast", "start": 0.3, "end": 0.5},
    {"word": "ship", "start": 0.5, "end": 0.7},
    {"word": "faster", "start": 0.7, "end": 1.0},
]

SINGLE_WORD = [
    {"word": "Hello", "start": 0.0, "end": 0.5},
]

MANY_WORDS = [
    {"word": "One", "start": 0.0, "end": 0.2},
    {"word": "two", "start": 0.2, "end": 0.4},
    {"word": "three", "start": 0.4, "end": 0.6},
    {"word": "four", "start": 0.6, "end": 0.8},
    {"word": "five", "start": 0.8, "end": 1.0},
    {"word": "six", "start": 1.0, "end": 1.2},
    {"word": "seven", "start": 1.2, "end": 1.4},
    {"word": "eight", "start": 1.4, "end": 1.6},
]


@pytest.fixture
def core_silence():
    return TimestampCore(TIMESTAMPS_WITH_SILENCE)


@pytest.fixture
def scene():
    return SubtitleScene(timestamps=TIMESTAMPS_WITH_SILENCE)


@pytest.fixture
def scene_tight():
    return SubtitleScene(timestamps=TIMESTAMPS_TIGHT)


# ---------------------------------------------------------------------------
# Subtitle grouping logic
# ---------------------------------------------------------------------------

class TestGroupSubtitles:
    def test_splits_on_punctuation(self, core_silence):
        """Words ending with . ? ! should end a block."""
        blocks = group_subtitles(core_silence.words)
        # "creativity." ends with period → block split after it
        first_block_texts = [w["text"] for w in blocks[0]["words"]]
        assert "creativity." in first_block_texts
        # Next block should start with "It"
        assert blocks[1]["words"][0]["text"] == "It"

    def test_splits_on_silence_gap(self, core_silence):
        """Silence gap > threshold forces a new block."""
        blocks = group_subtitles(core_silence.words)
        # The 0.8s gap between "creativity." and "It" forces a split
        assert len(blocks) >= 2
        assert blocks[0]["end"] <= 1.8
        assert blocks[1]["start"] >= 2.6

    def test_splits_on_max_words(self):
        """Blocks should not exceed max_words_per_line."""
        core = TimestampCore(MANY_WORDS)
        blocks = group_subtitles(core.words, max_words_per_line=4)
        for block in blocks:
            assert len(block["words"]) <= 4

    def test_block_timing(self, core_silence):
        """Each block start/end matches its first/last word."""
        blocks = group_subtitles(core_silence.words)
        for block in blocks:
            assert block["start"] == block["words"][0]["start"]
            assert block["end"] == block["words"][-1]["end"]
            assert block["duration"] == pytest.approx(
                block["end"] - block["start"]
            )

    def test_single_word(self):
        """A single word should produce exactly one block."""
        core = TimestampCore(SINGLE_WORD)
        blocks = group_subtitles(core.words)
        assert len(blocks) == 1
        assert len(blocks[0]["words"]) == 1
        assert blocks[0]["words"][0]["text"] == "Hello"

    def test_empty_input(self):
        """Empty input returns empty list."""
        blocks = group_subtitles([])
        assert blocks == []

    def test_all_words_accounted_for(self, core_silence):
        """Every word must appear in exactly one block."""
        blocks = group_subtitles(core_silence.words)
        all_texts = []
        for block in blocks:
            all_texts.extend(w["text"] for w in block["words"])
        expected = [w["text"] for w in core_silence.words]
        assert all_texts == expected

    def test_duration_cap(self):
        """Blocks should respect max_block_duration."""
        # 10 tight words spanning 5 seconds
        long_words = [
            {"word": f"w{i}", "start": i * 0.5, "end": (i + 1) * 0.5}
            for i in range(10)
        ]
        core = TimestampCore(long_words)
        blocks = group_subtitles(
            core.words,
            max_words_per_line=20,  # don't split on word count
            max_block_duration=2.0,
        )
        for block in blocks:
            assert block["duration"] <= 2.5  # small tolerance


# ---------------------------------------------------------------------------
# Subtitle layout
# ---------------------------------------------------------------------------

class TestSubtitleLayout:
    def test_bottom_positioning(self, scene):
        """Words should be in the bottom region of the canvas."""
        for positioned_words in scene._laid_out_blocks:
            for w in positioned_words:
                # Should be in the bottom 25% of the canvas
                assert w["render_y"] > scene.resolution[1] * 0.7

    def test_horizontal_centering(self, scene):
        """Words should be roughly centered horizontally."""
        canvas_w = scene.resolution[0]
        center = canvas_w / 2

        for positioned_words in scene._laid_out_blocks:
            if not positioned_words:
                continue
            # Compute bounding box of the line
            min_x = min(w["render_x"] for w in positioned_words)
            max_x = max(
                w["render_x"] + w["render_width"] for w in positioned_words
            )
            block_center = (min_x + max_x) / 2
            # Should be within 10% of canvas center
            assert abs(block_center - center) < canvas_w * 0.1

    def test_max_width_constraint(self, scene):
        """No line should exceed 75% of canvas width."""
        canvas_w = scene.resolution[0]
        max_w = canvas_w * 0.75

        for positioned_words in scene._laid_out_blocks:
            if not positioned_words:
                continue
            min_x = min(w["render_x"] for w in positioned_words)
            max_x = max(
                w["render_x"] + w["render_width"] for w in positioned_words
            )
            line_w = max_x - min_x
            assert line_w <= max_w + 50  # small tolerance for word spacing


# ---------------------------------------------------------------------------
# Highlight logic
# ---------------------------------------------------------------------------

class TestHighlightLogic:
    def test_active_word_detection(self, scene):
        """TimestampCore should find the active word at any given time."""
        # At t=0.2, "AI" should be active
        word = scene.timestamp_core.get_current_word(0.2)
        assert word is not None
        assert word["text"] == "AI"

    def test_no_word_during_silence(self, scene):
        """No word should be active during the silence gap."""
        word = scene.timestamp_core.get_current_word(2.0)
        assert word is None

    def test_highlight_switches_between_words(self, scene):
        """Different words should be active at different times."""
        w1 = scene.timestamp_core.get_current_word(0.2)
        w2 = scene.timestamp_core.get_current_word(0.6)
        assert w1 is not None and w2 is not None
        assert w1["text"] != w2["text"]
        assert w1["text"] == "AI"
        assert w2["text"] == "doesn't"


# ---------------------------------------------------------------------------
# Silence handling
# ---------------------------------------------------------------------------

class TestSilenceHandling:
    def test_silences_detected(self, scene):
        """Silence gaps should be detected by TimestampCore."""
        silences = scene.timestamp_core.silences
        assert len(silences) >= 1
        assert silences[0]["start"] == pytest.approx(1.8)
        assert silences[0]["end"] == pytest.approx(2.6)

    def test_no_block_spans_silence(self, scene):
        """No subtitle block should span across a silence gap."""
        for block in scene.blocks:
            # Check that no silence gap falls within the block
            for silence in scene.timestamp_core.silences:
                # Silence starts after block starts and before block ends
                if (silence["start"] > block["start"]
                        and silence["start"] < block["end"]):
                    # This would mean the block spans the silence — fail
                    pytest.fail(
                        f"Block {block['start']:.2f}–{block['end']:.2f} "
                        f"spans silence {silence['start']:.2f}–{silence['end']:.2f}"
                    )


# ---------------------------------------------------------------------------
# SubtitleScene initialization
# ---------------------------------------------------------------------------

class TestSubtitleSceneInit:
    def test_word_count(self, scene):
        assert len(scene.words) == 7

    def test_auto_duration(self, scene):
        assert scene.duration == pytest.approx(3.6)

    def test_blocks_created(self, scene):
        assert len(scene.blocks) >= 2

    def test_repr(self, scene):
        r = repr(scene)
        assert "SubtitleScene" in r
        assert "words=7" in r
        assert "blocks=" in r

    def test_timestamp_core_initialized(self, scene):
        assert scene.timestamp_core is not None
        assert scene.timestamp_core.word_count == 7

    def test_custom_resolution(self):
        s = SubtitleScene(
            timestamps=TIMESTAMPS_TIGHT, resolution=(1280, 720)
        )
        assert s.resolution == (1280, 720)


# ---------------------------------------------------------------------------
# Build (integration — does not write to disk)
# ---------------------------------------------------------------------------

class TestSubtitleSceneBuild:
    def test_build_returns_clip(self, scene):
        clip = scene.build()
        assert clip is not None
        assert clip.duration == pytest.approx(3.6)

    def test_build_correct_size(self, scene):
        clip = scene.build()
        assert (
            clip.size == list(scene.resolution)
            or clip.size == scene.resolution
        )

    def test_build_tight_data(self, scene_tight):
        """Build should work with tightly packed words (no silence)."""
        clip = scene_tight.build()
        assert clip is not None
        assert clip.duration == pytest.approx(1.0)

    def test_single_word_build(self):
        """Build should work with just one word."""
        s = SubtitleScene(timestamps=SINGLE_WORD)
        clip = s.build()
        assert clip is not None
        assert clip.duration == pytest.approx(0.5)
