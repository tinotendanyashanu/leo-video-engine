"""
Tests for engine.timing.timestamp_core — TimestampCore v1.

Run with:
    python -m pytest tests/test_timestamp_core.py -v
"""

import pytest

from engine.timing.timestamp_core import (
    TimestampCore,
    TimestampMergeError,
    TimestampValidationError,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

VALID_DATA = [
    {"word": "AI", "start": 0.0, "end": 0.4},
    {"word": "doesn't", "start": 0.4, "end": 0.8},
    {"word": "replace", "start": 0.8, "end": 1.2},
    {"word": "creativity", "start": 2.0, "end": 2.6},
    {"word": "it", "start": 2.6, "end": 2.8},
    {"word": "amplifies", "start": 2.8, "end": 3.4},
    {"word": "it", "start": 3.4, "end": 3.6},
]


@pytest.fixture
def core():
    """Return a TimestampCore built from valid sample data."""
    return TimestampCore(VALID_DATA)


# ---------------------------------------------------------------------------
# Initialization / Normalization
# ---------------------------------------------------------------------------

class TestInitAndNormalize:
    def test_word_count(self, core):
        assert core.word_count == 7

    def test_sequential_ids(self, core):
        ids = [w["id"] for w in core.words]
        assert ids == list(range(7))

    def test_duration_computed(self, core):
        for w in core.words:
            assert w["duration"] == pytest.approx(w["end"] - w["start"])

    def test_text_preserved(self, core):
        texts = [w["text"] for w in core.words]
        expected = ["AI", "doesn't", "replace", "creativity",
                    "it", "amplifies", "it"]
        assert texts == expected

    def test_extra_keys_stripped(self):
        data = [{"word": "hello", "start": 0, "end": 0.5, "speaker": "A"}]
        c = TimestampCore(data)
        assert "speaker" not in c.words[0]

    def test_total_duration(self, core):
        assert core.total_duration == pytest.approx(3.6)

    def test_repr(self, core):
        r = repr(core)
        assert "TimestampCore" in r
        assert "words=7" in r


# ---------------------------------------------------------------------------
# Validation errors
# ---------------------------------------------------------------------------

class TestValidation:
    def test_not_a_list(self):
        with pytest.raises(TimestampValidationError, match="list"):
            TimestampCore("not a list")

    def test_empty_list(self):
        with pytest.raises(TimestampValidationError, match="empty"):
            TimestampCore([])

    def test_item_not_dict(self):
        with pytest.raises(TimestampValidationError, match="not a dict"):
            TimestampCore(["bad"])

    def test_missing_word_key(self):
        with pytest.raises(TimestampValidationError, match="missing key"):
            TimestampCore([{"start": 0, "end": 1}])

    def test_missing_start_key(self):
        with pytest.raises(TimestampValidationError, match="missing key"):
            TimestampCore([{"word": "hi", "end": 1}])

    def test_missing_end_key(self):
        with pytest.raises(TimestampValidationError, match="missing key"):
            TimestampCore([{"word": "hi", "start": 0}])

    def test_non_numeric_start(self):
        with pytest.raises(TimestampValidationError, match="numeric"):
            TimestampCore([{"word": "hi", "start": "x", "end": 1}])

    def test_negative_start(self):
        with pytest.raises(TimestampValidationError, match="negative start"):
            TimestampCore([{"word": "hi", "start": -1, "end": 0.5}])

    def test_negative_end(self):
        with pytest.raises(TimestampValidationError, match="negative end"):
            TimestampCore([{"word": "hi", "start": 0, "end": -1}])

    def test_start_equals_end(self):
        with pytest.raises(TimestampValidationError, match="strictly less"):
            TimestampCore([{"word": "hi", "start": 1.0, "end": 1.0}])

    def test_start_greater_than_end(self):
        with pytest.raises(TimestampValidationError, match="strictly less"):
            TimestampCore([{"word": "hi", "start": 2.0, "end": 1.0}])

    def test_unsorted(self):
        data = [
            {"word": "b", "start": 1.0, "end": 1.5},
            {"word": "a", "start": 0.0, "end": 0.5},
        ]
        with pytest.raises(TimestampValidationError, match="not sorted"):
            TimestampCore(data)

    def test_overlapping(self):
        data = [
            {"word": "a", "start": 0.0, "end": 1.0},
            {"word": "b", "start": 0.5, "end": 1.5},
        ]
        with pytest.raises(TimestampValidationError, match="Overlap"):
            TimestampCore(data)


# ---------------------------------------------------------------------------
# Silence detection
# ---------------------------------------------------------------------------

class TestSilences:
    def test_detect_silences(self, core):
        silences = core.detect_silences(threshold=0.5)
        assert len(silences) == 1
        assert silences[0]["start"] == pytest.approx(1.2)
        assert silences[0]["end"] == pytest.approx(2.0)
        assert silences[0]["duration"] == pytest.approx(0.8)

    def test_no_silences_tight_data(self):
        data = [
            {"word": "a", "start": 0.0, "end": 0.5},
            {"word": "b", "start": 0.5, "end": 1.0},
            {"word": "c", "start": 1.0, "end": 1.5},
        ]
        c = TimestampCore(data)
        assert c.detect_silences(threshold=0.5) == []

    def test_custom_threshold(self, core):
        # With threshold=0.1, the 0.8s gap should still be found
        silences = core.detect_silences(threshold=0.1)
        assert len(silences) == 1

    def test_stored_on_instance(self, core):
        core.detect_silences()
        assert core.silences is not None
        assert isinstance(core.silences, list)


# ---------------------------------------------------------------------------
# Layout merge
# ---------------------------------------------------------------------------

class TestMergeWithLayout:
    def test_successful_merge(self, core):
        layout = [
            {"word": "AI", "x": 100, "y": 200, "width": 40, "height": 30},
            {"word": "doesn't", "x": 150, "y": 200, "width": 80, "height": 30},
            {"word": "replace", "x": 240, "y": 200, "width": 75, "height": 30},
            {"word": "creativity", "x": 100, "y": 250, "width": 120, "height": 30},
            {"word": "it", "x": 230, "y": 250, "width": 25, "height": 30},
            {"word": "amplifies", "x": 265, "y": 250, "width": 100, "height": 30},
            {"word": "it", "x": 375, "y": 250, "width": 25, "height": 30},
        ]
        merged = core.merge_with_layout(layout)
        assert len(merged) == 7

        first = merged[0]
        assert first["id"] == 0
        assert first["text"] == "AI"
        assert first["x"] == 100
        assert first["start"] == pytest.approx(0.0)
        assert first["duration"] == pytest.approx(0.4)

    def test_count_mismatch(self, core):
        layout = [{"word": "AI", "x": 0, "y": 0}]
        with pytest.raises(TimestampMergeError, match="count mismatch"):
            core.merge_with_layout(layout)

    def test_word_text_mismatch(self, core):
        layout = [{"word": "WRONG", "x": 0, "y": 0}] * 7
        with pytest.raises(TimestampMergeError, match="Word mismatch"):
            core.merge_with_layout(layout)


# ---------------------------------------------------------------------------
# Time-based queries
# ---------------------------------------------------------------------------

class TestTimeQueries:
    def test_get_active_words_single(self, core):
        active = core.get_active_words(0.2)
        assert len(active) == 1
        assert active[0]["text"] == "AI"

    def test_get_active_words_boundary(self, core):
        # t=0.4 is start of "doesn't" (inclusive) and end of "AI" (exclusive)
        active = core.get_active_words(0.4)
        assert len(active) == 1
        assert active[0]["text"] == "doesn't"

    def test_get_active_words_gap(self, core):
        # t=1.5 is in the silence gap — no words active
        active = core.get_active_words(1.5)
        assert len(active) == 0

    def test_get_current_word(self, core):
        w = core.get_current_word(0.6)
        assert w is not None
        assert w["text"] == "doesn't"

    def test_get_current_word_none(self, core):
        assert core.get_current_word(1.5) is None

    def test_get_current_word_last(self, core):
        w = core.get_current_word(3.5)
        assert w is not None
        assert w["text"] == "it"
