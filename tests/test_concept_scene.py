"""
Tests for engine.scenes.concept_scene — ConceptScene v1.

Run with:
    python -m pytest tests/test_concept_scene.py -v
"""

import pytest

from engine.scenes.concept_scene import (
    ConceptScene,
    ease_in_out,
    scale_for_word,
    centered_position,
    MAX_SCALE,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

TIMESTAMPS = [
    {"word": "AI", "start": 0.0, "end": 0.4},
    {"word": "doesn't", "start": 0.4, "end": 0.8},
    {"word": "replace", "start": 0.8, "end": 1.2},
    {"word": "developers.", "start": 1.2, "end": 1.8},
]

LINES = ["AI doesn't replace", "developers."]


@pytest.fixture
def scene():
    """Return a ConceptScene built from test data."""
    return ConceptScene(lines=LINES, timestamps=TIMESTAMPS)


# ---------------------------------------------------------------------------
# Easing function
# ---------------------------------------------------------------------------

class TestEaseInOut:
    def test_zero(self):
        assert ease_in_out(0.0) == pytest.approx(0.0)

    def test_half(self):
        assert ease_in_out(0.5) == pytest.approx(0.5)

    def test_one(self):
        assert ease_in_out(1.0) == pytest.approx(1.0)

    def test_quarter(self):
        # 3*(0.25)^2 - 2*(0.25)^3 = 0.1875 - 0.03125 = 0.15625
        assert ease_in_out(0.25) == pytest.approx(0.15625)

    def test_clamps_negative(self):
        assert ease_in_out(-0.5) == pytest.approx(0.0)

    def test_clamps_above_one(self):
        assert ease_in_out(1.5) == pytest.approx(1.0)

    def test_monotonic(self):
        """Easing should be monotonically increasing on [0, 1]."""
        prev = 0.0
        for i in range(1, 101):
            p = i / 100.0
            val = ease_in_out(p)
            assert val >= prev
            prev = val


# ---------------------------------------------------------------------------
# Scale logic
# ---------------------------------------------------------------------------

class TestScaleForWord:
    def test_before_word(self):
        word = {"start": 1.0, "end": 2.0, "duration": 1.0}
        assert scale_for_word(0.5, word) == 1.0

    def test_after_word(self):
        word = {"start": 1.0, "end": 2.0, "duration": 1.0}
        assert scale_for_word(2.5, word) == 1.0

    def test_at_start(self):
        word = {"start": 1.0, "end": 2.0, "duration": 1.0}
        # progress=0 → eased=0 → scale=1.0
        assert scale_for_word(1.0, word) == pytest.approx(1.0)

    def test_at_end(self):
        word = {"start": 1.0, "end": 2.0, "duration": 1.0}
        # progress=1 → eased=1 → scale=MAX_SCALE
        assert scale_for_word(2.0, word) == pytest.approx(MAX_SCALE)

    def test_at_midpoint(self):
        word = {"start": 0.0, "end": 1.0, "duration": 1.0}
        # progress=0.5 → eased=0.5 → scale=1.025
        expected = 1.0 + (MAX_SCALE - 1.0) * 0.5
        assert scale_for_word(0.5, word) == pytest.approx(expected)

    def test_zero_duration(self):
        word = {"start": 1.0, "end": 1.0, "duration": 0.0}
        assert scale_for_word(1.0, word) == 1.0


# ---------------------------------------------------------------------------
# Centered position
# ---------------------------------------------------------------------------

class TestCenteredPosition:
    def test_no_scale(self):
        word = {"x": 100, "y": 200, "width": 80, "height": 40}
        x, y = centered_position(word, 1.0)
        assert x == pytest.approx(100.0)
        assert y == pytest.approx(200.0)

    def test_with_scale(self):
        word = {"x": 100, "y": 200, "width": 80, "height": 40}
        scale = 1.05
        x, y = centered_position(word, scale)

        new_w = 80 * 1.05  # 84
        new_h = 40 * 1.05  # 42
        dx = (new_w - 80) / 2  # 2
        dy = (new_h - 40) / 2  # 1

        assert x == pytest.approx(100 - dx)
        assert y == pytest.approx(200 - dy)

    def test_symmetry(self):
        """Scaling should shift equally in both directions."""
        word = {"x": 500, "y": 300, "width": 100, "height": 50}
        scale = 1.10
        x, y = centered_position(word, scale)

        # Center should remain the same
        orig_cx = 500 + 100 / 2
        orig_cy = 300 + 50 / 2
        new_cx = x + (100 * scale) / 2
        new_cy = y + (50 * scale) / 2

        assert new_cx == pytest.approx(orig_cx)
        assert new_cy == pytest.approx(orig_cy)


# ---------------------------------------------------------------------------
# ConceptScene initialization
# ---------------------------------------------------------------------------

class TestConceptSceneInit:
    def test_word_count(self, scene):
        assert len(scene.words) == 4

    def test_auto_duration(self, scene):
        assert scene.duration == pytest.approx(1.8)

    def test_explicit_duration(self):
        s = ConceptScene(lines=LINES, timestamps=TIMESTAMPS, duration=5.0)
        assert s.duration == pytest.approx(5.0)

    def test_merged_words_have_timing(self, scene):
        for w in scene.words:
            assert "start" in w
            assert "end" in w
            assert "duration" in w

    def test_merged_words_have_layout(self, scene):
        for w in scene.words:
            assert "x" in w
            assert "y" in w
            assert "width" in w
            assert "height" in w

    def test_timestamp_core_preserved(self, scene):
        assert isinstance(scene.timestamp_core, object)
        assert scene.timestamp_core.word_count == 4

    def test_repr(self, scene):
        r = repr(scene)
        assert "ConceptScene" in r
        assert "words=4" in r


# ---------------------------------------------------------------------------
# Build (integration — does not write to disk)
# ---------------------------------------------------------------------------

class TestConceptSceneBuild:
    def test_build_returns_clip(self, scene):
        clip = scene.build()
        assert clip is not None
        assert clip.duration == pytest.approx(1.8)

    def test_build_correct_size(self, scene):
        clip = scene.build()
        assert clip.size == list(scene.resolution) or clip.size == scene.resolution
