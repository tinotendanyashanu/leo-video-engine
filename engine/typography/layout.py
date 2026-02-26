"""
Word-Level Layout Engine — Core typography infrastructure for the Leo Video Engine.

Computes per-word positions, sizes, and metadata for any text block. The output
structure is designed for reuse across concept scenes, subtitle timing,
timestamp-based glow triggers, and future diagram overlays.

Usage:
    from engine.typography.layout import WordLayout, LayoutConfig

    layout = WordLayout(
        text="AI amplifies human potential",
        glow_keywords=["amplifies"],
        font_path="assets/fonts/InterDisplay-SemiBold.ttf",
        font_size=90,
    )
    words = layout.compute()
    # → List[WordInfo] with x, y, width, height, highlight, line_index
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Project-root bootstrap
# ---------------------------------------------------------------------------
_TYPOGRAPHY_DIR = os.path.dirname(os.path.abspath(__file__))
_ENGINE_DIR = os.path.dirname(_TYPOGRAPHY_DIR)
_PROJECT_ROOT = os.path.dirname(_ENGINE_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from config import BRAND


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class WordInfo:
    """Per-word rendering metadata.

    This is the foundational data structure of the typography engine.
    Every word rendered by the system carries this information, enabling
    downstream consumers (subtitle engine, timestamp triggers, glow
    renderer) to operate on individual words without re-computation.
    """
    text: str
    x: int
    y: int
    width: int
    height: int
    line_index: int
    highlight: bool

    def to_dict(self) -> dict:
        """Serialize to plain dict — useful for JSON/timestamp export."""
        return {
            "word": self.text,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "line_index": self.line_index,
            "highlight": self.highlight,
        }


@dataclass
class BoundingBox:
    """Bounding box of the entire text block after layout."""
    x: int
    y: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def bottom(self) -> int:
        return self.y + self.height

    @property
    def center(self) -> Tuple[int, int]:
        return self.x + self.width // 2, self.y + self.height // 2


@dataclass
class LayoutConfig:
    """Configuration for the word-level layout engine.

    Attributes
    ----------
    max_width_ratio : float
        Maximum content width as a fraction of canvas width (0.65–0.75).
    word_spacing : int
        Horizontal gap between words in pixels.
    line_spacing_factor : float
        Multiplier on line height for vertical spacing (1.0 = tight, 1.5 = airy).
    letter_spacing : int
        Extra horizontal pixels between characters within a word.
    alignment : str
        'left' or 'center' — how the block is positioned horizontally.
    x_offset_ratio : float
        Horizontal offset from left edge as fraction of canvas width.
        Used when alignment='left'. Typically 0.12–0.15.
    y_offset_ratio : float
        Vertical position bias. 0.0 = top, 0.5 = center, 1.0 = bottom.
        Concept scenes use ~0.46 (slightly above center).
    min_orphan_words : int
        Minimum words on the last line. If fewer, redistribute from
        the previous line to avoid awkward orphans.
    resolution : tuple[int, int]
        Canvas resolution (width, height).
    """
    max_width_ratio: float = 0.68
    word_spacing: int = 18
    line_spacing_factor: float = 1.45
    letter_spacing: int = 4
    alignment: str = "left"
    x_offset_ratio: float = 0.13
    y_offset_ratio: float = 0.46
    min_orphan_words: int = 2
    resolution: Tuple[int, int] = (1920, 1080)


# ---------------------------------------------------------------------------
# Font utilities
# ---------------------------------------------------------------------------

def _load_font(path: str | None, size: int) -> ImageFont.FreeTypeFont:
    """Load a TrueType font, falling back to system fonts if needed."""
    if path and os.path.isfile(path):
        return ImageFont.truetype(path, size)

    # Resolve relative to project root
    if path:
        abs_path = os.path.join(_PROJECT_ROOT, path)
        if os.path.isfile(abs_path):
            return ImageFont.truetype(abs_path, size)

    fallbacks = [
        os.path.join(_PROJECT_ROOT, "assets", "fonts", "InterDisplay-SemiBold.ttf"),
        os.path.join(_PROJECT_ROOT, "assets", "fonts", "InterDisplay-Bold.ttf"),
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for fb in fallbacks:
        if os.path.isfile(fb):
            return ImageFont.truetype(fb, size)

    return ImageFont.load_default()


def _measure_word(
    text: str,
    font: ImageFont.FreeTypeFont,
    letter_spacing: int = 0,
) -> Tuple[int, int]:
    """Measure a single word accounting for letter spacing.

    Returns (width, height).
    """
    if not text:
        return 0, 0

    dummy = Image.new("RGBA", (1, 1))
    draw = ImageDraw.Draw(dummy)

    if letter_spacing == 0:
        bbox = draw.textbbox((0, 0), text, font=font)
        return bbox[2] - bbox[0], bbox[3] - bbox[1]

    # Character-by-character measurement for custom letter spacing
    total_w = 0
    max_h = 0
    for i, ch in enumerate(text):
        bbox = draw.textbbox((0, 0), ch, font=font)
        ch_w = bbox[2] - bbox[0]
        ch_h = bbox[3] - bbox[1]
        total_w += ch_w
        if i < len(text) - 1:
            total_w += letter_spacing
        max_h = max(max_h, ch_h)

    return total_w, max_h


# ---------------------------------------------------------------------------
# WordLayout engine
# ---------------------------------------------------------------------------

class WordLayout:
    """Word-level layout engine.

    Takes a text string (or pre-split lines), glow keywords, font
    configuration, and layout config. Produces a list of ``WordInfo``
    objects with precise positions for every word.

    Parameters
    ----------
    text : str
        Input text. Will be smart-wrapped into lines.
    glow_keywords : list[str]
        Words that should have ``highlight=True``.
    font_path : str | None
        Path to .ttf font.
    font_size : int
        Font size in pixels.
    config : LayoutConfig | None
        Layout configuration. Uses sensible defaults if None.
    """

    def __init__(
        self,
        text: str,
        glow_keywords: List[str] | None = None,
        font_path: str | None = None,
        font_size: int = 90,
        config: LayoutConfig | None = None,
    ) -> None:
        self.text = text
        self.glow_keywords = [kw.lower() for kw in (glow_keywords or [])]
        self.font_size = font_size
        self.config = config or LayoutConfig()
        self.font = _load_font(font_path, font_size)

        # Computed results (populated by compute())
        self._words: List[WordInfo] = []
        self._bounding_box: Optional[BoundingBox] = None
        self._computed = False

    # ── public API ─────────────────────────────────────────────────────

    def compute(self) -> List[WordInfo]:
        """Run the layout engine and return word-level metadata.

        Returns
        -------
        list[WordInfo]
            Positioned words with all metadata populated.
        """
        if self._computed:
            return self._words

        raw_words = self.text.split()
        if not raw_words:
            self._computed = True
            return self._words

        # Step 1: Measure all words
        measurements = []
        for word in raw_words:
            w, h = _measure_word(word, self.font, self.config.letter_spacing)
            measurements.append((word, w, h))

        # Step 2: Wrap into lines
        lines = self._wrap_lines(measurements)

        # Step 3: Anti-orphan redistribution
        lines = self._fix_orphans(lines)

        # Step 4: Position words
        self._words = self._position_words(lines)

        # Step 5: Compute bounding box
        self._compute_bounding_box()

        self._computed = True
        return self._words

    def get_bounding_box(self) -> BoundingBox:
        """Return the bounding box of the entire text block.

        Must call ``compute()`` first.
        """
        if not self._computed:
            self.compute()
        assert self._bounding_box is not None
        return self._bounding_box

    def get_words_as_dicts(self) -> List[dict]:
        """Return word layout as a list of plain dicts (for JSON export)."""
        if not self._computed:
            self.compute()
        return [w.to_dict() for w in self._words]

    # ── line wrapping ──────────────────────────────────────────────────

    def _wrap_lines(
        self, measurements: List[Tuple[str, int, int]]
    ) -> List[List[Tuple[str, int, int]]]:
        """Wrap measured words into lines respecting max content width.

        Returns a list of lines, each being a list of (word, width, height).
        """
        canvas_w = self.config.resolution[0]
        max_content_w = int(canvas_w * self.config.max_width_ratio)
        spacing = self.config.word_spacing

        lines: List[List[Tuple[str, int, int]]] = []
        current_line: List[Tuple[str, int, int]] = []
        current_width = 0

        for word, w, h in measurements:
            # Width if we add this word to the current line
            needed = w if not current_line else current_width + spacing + w

            if needed > max_content_w and current_line:
                # Start a new line
                lines.append(current_line)
                current_line = [(word, w, h)]
                current_width = w
            else:
                current_line.append((word, w, h))
                current_width = needed

        if current_line:
            lines.append(current_line)

        return lines

    def _fix_orphans(
        self, lines: List[List[Tuple[str, int, int]]]
    ) -> List[List[Tuple[str, int, int]]]:
        """Avoid awkward single-word last lines.

        If the last line has fewer than ``min_orphan_words`` words and
        the second-to-last line has enough words, pull one word down
        from the previous line.
        """
        if len(lines) < 2:
            return lines

        last = lines[-1]
        prev = lines[-2]

        if len(last) < self.config.min_orphan_words and len(prev) > 2:
            # Move the last word from the previous line to the start of the last line
            moved = prev.pop()
            last.insert(0, moved)

        return lines

    # ── positioning ────────────────────────────────────────────────────

    def _position_words(
        self, lines: List[List[Tuple[str, int, int]]]
    ) -> List[WordInfo]:
        """Assign x, y coordinates to each word based on layout config."""
        canvas_w, canvas_h = self.config.resolution
        spacing = self.config.word_spacing
        ls_factor = self.config.line_spacing_factor

        # Compute per-line widths and max line height
        line_widths = []
        line_heights = []
        for line in lines:
            lw = sum(w for _, w, _ in line) + spacing * max(0, len(line) - 1)
            lh = max(h for _, _, h in line) if line else 0
            line_widths.append(lw)
            line_heights.append(lh)

        # Total block height
        total_block_h = 0
        for i, lh in enumerate(line_heights):
            total_block_h += lh
            if i < len(line_heights) - 1:
                total_block_h += int(lh * (ls_factor - 1.0))

        # Block vertical start — biased by y_offset_ratio
        block_y = int(canvas_h * self.config.y_offset_ratio - total_block_h / 2)
        block_y = max(block_y, 60)  # safe top margin

        # Block horizontal start
        if self.config.alignment == "left":
            block_x = int(canvas_w * self.config.x_offset_ratio)
        else:
            # Center alignment — compute per line
            block_x = 0  # unused, per-line centering below

        words: List[WordInfo] = []
        cur_y = block_y

        for line_idx, line in enumerate(lines):
            lw = line_widths[line_idx]
            lh = line_heights[line_idx]

            if self.config.alignment == "center":
                line_x = (canvas_w - lw) // 2
            else:
                line_x = block_x

            cursor_x = line_x

            for word_text, word_w, word_h in line:
                # Determine highlight status
                clean = word_text.strip(".,!?;:'\"").lower()
                is_highlight = clean in self.glow_keywords

                words.append(WordInfo(
                    text=word_text,
                    x=cursor_x,
                    y=cur_y,
                    width=word_w,
                    height=word_h,
                    line_index=line_idx,
                    highlight=is_highlight,
                ))

                cursor_x += word_w + spacing

            cur_y += int(lh * ls_factor)

        return words

    def _compute_bounding_box(self) -> None:
        """Compute the bounding box encompassing all words."""
        if not self._words:
            self._bounding_box = BoundingBox(0, 0, 0, 0)
            return

        min_x = min(w.x for w in self._words)
        min_y = min(w.y for w in self._words)
        max_x = max(w.x + w.width for w in self._words)
        max_y = max(w.y + w.height for w in self._words)

        self._bounding_box = BoundingBox(
            x=min_x,
            y=min_y,
            width=max_x - min_x,
            height=max_y - min_y,
        )


# ---------------------------------------------------------------------------
# Concept scene layout preset
# ---------------------------------------------------------------------------

CONCEPT_LAYOUT_CONFIG = LayoutConfig(
    max_width_ratio=0.68,
    word_spacing=18,
    line_spacing_factor=1.45,
    letter_spacing=4,
    alignment="center",
    x_offset_ratio=0.13,
    y_offset_ratio=0.47,
    min_orphan_words=2,
)


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    layout = WordLayout(
        text="AI amplifies human potential when guided with intention and clarity",
        glow_keywords=["amplifies", "intention"],
        font_path=os.path.join(_PROJECT_ROOT, "assets", "fonts", "InterDisplay-SemiBold.ttf"),
        font_size=90,
    )
    words = layout.compute()
    bbox = layout.get_bounding_box()

    print(f"📐 Layout: {len(words)} words, bounding box: {bbox}")
    for w in words:
        marker = "🟢" if w.highlight else "  "
        print(f"  {marker} L{w.line_index} | '{w.text}' @ ({w.x}, {w.y}) "
              f"{w.width}×{w.height}")
