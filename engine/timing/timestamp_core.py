"""
TimestampCore v1 — Pure timing intelligence layer for the Leo Video Engine.

Accepts Whisper-compatible word-level timestamp data, validates structure,
normalizes into a clean internal model, detects silence gaps, merges with
layout engine output, and supports time-based queries.

Architectural constraints:
    - Pure Python (no external dependencies)
    - No rendering, animation, or GPU logic
    - Fully deterministic
    - Rendering-agnostic

Future extension hooks (not yet implemented):
    - Sentence grouping
    - Beat detection
    - Emotion tagging
    - Phrase clustering
    - Scene transition triggers
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Precision constant
# ---------------------------------------------------------------------------

_PRECISION = 4  # decimal places for time rounding


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------

class TimestampValidationError(ValueError):
    """Raised when timestamp data fails structural validation."""


class TimestampMergeError(ValueError):
    """Raised when layout data cannot be merged with timestamp data."""


# ---------------------------------------------------------------------------
# Core class
# ---------------------------------------------------------------------------

class TimestampCore:
    """Pure timing engine for word-level timestamp data.

    Parameters
    ----------
    timestamp_data : list[dict]
        Whisper-compatible word-level timestamps.  Each dict must contain
        ``word`` (str), ``start`` (numeric), and ``end`` (numeric).

    Attributes
    ----------
    raw_data : list[dict]
        Original unmodified input.
    words : list[dict]
        Normalized word records with ``id``, ``text``, ``start``, ``end``,
        and ``duration``.
    silences : list[dict]
        Detected silence gaps (populated by :meth:`detect_silences`).

    Raises
    ------
    TimestampValidationError
        If *timestamp_data* fails any structural check during init.
    """

    def __init__(self, timestamp_data: List[Dict[str, Any]]) -> None:
        self.raw_data: List[Dict[str, Any]] = timestamp_data
        self.words: List[Dict[str, Any]] = []
        self.silences: List[Dict[str, float]] = []
        self.validate()
        self.normalize()

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self) -> None:
        """Validate the raw timestamp data.

        Checks performed (in order):
            1. Input is a non-empty list.
            2. Each item is a dict with keys ``word``, ``start``, ``end``.
            3. ``start`` and ``end`` are numeric (int or float).
            4. No negative timestamps.
            5. ``start < end`` for every word.
            6. Words are sorted by ``start`` time.
            7. No overlapping intervals (prev ``end`` <= next ``start``).

        Raises
        ------
        TimestampValidationError
            Descriptive message indicating the first violation found.
        """
        data = self.raw_data

        # --- type / emptiness ---
        if not isinstance(data, list):
            raise TimestampValidationError(
                f"Expected a list of timestamp dicts, got {type(data).__name__}."
            )
        if len(data) == 0:
            raise TimestampValidationError("Timestamp data must not be empty.")

        required_keys = {"word", "start", "end"}

        for idx, item in enumerate(data):
            # --- dict check ---
            if not isinstance(item, dict):
                raise TimestampValidationError(
                    f"Item at index {idx} is not a dict (got {type(item).__name__})."
                )

            # --- required keys ---
            missing = required_keys - item.keys()
            if missing:
                raise TimestampValidationError(
                    f"Item at index {idx} is missing key(s): "
                    f"{', '.join(sorted(missing))}."
                )

            word = item["word"]
            start = item["start"]
            end = item["end"]

            # --- numeric check ---
            if not isinstance(start, (int, float)):
                raise TimestampValidationError(
                    f"Item {idx} ('{word}'): 'start' must be numeric, "
                    f"got {type(start).__name__}."
                )
            if not isinstance(end, (int, float)):
                raise TimestampValidationError(
                    f"Item {idx} ('{word}'): 'end' must be numeric, "
                    f"got {type(end).__name__}."
                )

            # --- negative check ---
            if start < 0:
                raise TimestampValidationError(
                    f"Item {idx} ('{word}'): negative start time ({start})."
                )
            if end < 0:
                raise TimestampValidationError(
                    f"Item {idx} ('{word}'): negative end time ({end})."
                )

            # --- start < end ---
            if start >= end:
                raise TimestampValidationError(
                    f"Item {idx} ('{word}'): start ({start}) must be "
                    f"strictly less than end ({end})."
                )

        # --- sorted order ---
        for i in range(1, len(data)):
            if data[i]["start"] < data[i - 1]["start"]:
                raise TimestampValidationError(
                    f"Items are not sorted by start time: item {i} "
                    f"('{data[i]['word']}', start={data[i]['start']}) "
                    f"comes before item {i - 1} "
                    f"('{data[i - 1]['word']}', start={data[i - 1]['start']})."
                )

        # --- no overlaps ---
        for i in range(1, len(data)):
            if data[i]["start"] < data[i - 1]["end"]:
                raise TimestampValidationError(
                    f"Overlap detected: item {i - 1} ('{data[i - 1]['word']}') "
                    f"ends at {data[i - 1]['end']} but item {i} "
                    f"('{data[i]['word']}') starts at {data[i]['start']}."
                )

    # ------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------

    def normalize(self) -> None:
        """Normalize raw data into the internal word model.

        For each raw word, produces:
            - ``id``       — sequential integer (0-based)
            - ``text``     — the word string
            - ``start``    — float, rounded to :data:`_PRECISION`
            - ``end``      — float, rounded to :data:`_PRECISION`
            - ``duration`` — float, ``end - start``, rounded

        Extra keys present in the raw dicts are discarded.
        """
        self.words = []
        for idx, item in enumerate(self.raw_data):
            start = round(float(item["start"]), _PRECISION)
            end = round(float(item["end"]), _PRECISION)
            duration = round(end - start, _PRECISION)
            self.words.append({
                "id": idx,
                "text": item["word"],
                "start": start,
                "end": end,
                "duration": duration,
            })

    # ------------------------------------------------------------------
    # Silence detection
    # ------------------------------------------------------------------

    def detect_silences(self, threshold: float = 0.5) -> List[Dict[str, float]]:
        """Detect gaps between consecutive words that exceed *threshold*.

        Parameters
        ----------
        threshold : float
            Minimum gap duration (in seconds) to classify as silence.

        Returns
        -------
        list[dict]
            Each silence block contains ``start``, ``end``, and ``duration``.
        """
        self.silences = []
        for i in range(1, len(self.words)):
            gap_start = self.words[i - 1]["end"]
            gap_end = self.words[i]["start"]
            gap_duration = round(gap_end - gap_start, _PRECISION)
            if gap_duration >= threshold:
                self.silences.append({
                    "start": gap_start,
                    "end": gap_end,
                    "duration": gap_duration,
                })
        return self.silences

    # ------------------------------------------------------------------
    # Layout merge
    # ------------------------------------------------------------------

    def merge_with_layout(
        self, layout_words: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Merge normalized timing data with layout engine output.

        Parameters
        ----------
        layout_words : list[dict]
            Output of ``WordInfo.to_dict()`` (or equivalent).  Each dict
            **must** contain at least a ``"word"`` key.

        Returns
        -------
        list[dict]
            Unified records combining timing fields (``id``, ``text``,
            ``start``, ``end``, ``duration``) with all layout fields
            (``x``, ``y``, ``width``, ``height``, etc.).

        Raises
        ------
        TimestampMergeError
            If word counts differ or word text does not match in order.
        """
        if len(layout_words) != len(self.words):
            raise TimestampMergeError(
                f"Word count mismatch: timing has {len(self.words)} words, "
                f"layout has {len(layout_words)} words."
            )

        merged: List[Dict[str, Any]] = []
        for timing, layout in zip(self.words, layout_words):
            layout_text = layout.get("word", "")
            if timing["text"] != layout_text:
                raise TimestampMergeError(
                    f"Word mismatch at id {timing['id']}: timing has "
                    f"'{timing['text']}', layout has '{layout_text}'."
                )
            unified = {**timing}
            # Overlay all layout keys except 'word' (already stored as 'text')
            for key, value in layout.items():
                if key != "word":
                    unified[key] = value
            merged.append(unified)
        return merged

    # ------------------------------------------------------------------
    # Time-based queries
    # ------------------------------------------------------------------

    def get_active_words(self, t: float) -> List[Dict[str, Any]]:
        """Return all words active at time *t* (``start <= t < end``).

        Parameters
        ----------
        t : float
            Query time in seconds.

        Returns
        -------
        list[dict]
            Normalized word dicts active at time *t*.
        """
        return [w for w in self.words if w["start"] <= t < w["end"]]

    def get_current_word(self, t: float) -> Optional[Dict[str, Any]]:
        """Return the single word active at time *t*, or ``None``.

        If multiple words are active (shouldn't happen with valid data),
        returns the first match.

        Parameters
        ----------
        t : float
            Query time in seconds.

        Returns
        -------
        dict or None
        """
        for w in self.words:
            if w["start"] <= t < w["end"]:
                return w
        return None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @property
    def total_duration(self) -> float:
        """Total time span from first word start to last word end."""
        if not self.words:
            return 0.0
        return self.words[-1]["end"] - self.words[0]["start"]

    @property
    def word_count(self) -> int:
        """Number of normalized words."""
        return len(self.words)

    def __repr__(self) -> str:
        return (
            f"TimestampCore(words={self.word_count}, "
            f"duration={self.total_duration:.{_PRECISION}f}s)"
        )


# ---------------------------------------------------------------------------
# Standalone smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sample_data = [
        {"word": "AI", "start": 0.0, "end": 0.4},
        {"word": "doesn't", "start": 0.4, "end": 0.8},
        {"word": "replace", "start": 0.8, "end": 1.2},
        {"word": "creativity", "start": 2.0, "end": 2.6},
        {"word": "it", "start": 2.6, "end": 2.8},
        {"word": "amplifies", "start": 2.8, "end": 3.4},
        {"word": "it", "start": 3.4, "end": 3.6},
    ]

    core = TimestampCore(sample_data)
    print(f"✅ {core!r}\n")

    print("📝 Normalized words:")
    for w in core.words:
        print(f"  [{w['id']}] '{w['text']}' "
              f"{w['start']:.4f}–{w['end']:.4f}  ({w['duration']:.4f}s)")

    print(f"\n🔇 Silences (threshold=0.5):")
    silences = core.detect_silences(threshold=0.5)
    if silences:
        for s in silences:
            print(f"  {s['start']:.4f}–{s['end']:.4f}  ({s['duration']:.4f}s)")
    else:
        print("  None detected.")

    print(f"\n🎯 Word at t=0.6: {core.get_current_word(0.6)}")
    print(f"🎯 Word at t=1.5: {core.get_current_word(1.5)}")
    print(f"🎯 Word at t=2.7: {core.get_current_word(2.7)}")

    print(f"\n📍 Active words at t=0.4:")
    for w in core.get_active_words(0.4):
        print(f"  '{w['text']}' ({w['start']}–{w['end']})")
