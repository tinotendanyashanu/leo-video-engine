"""
SubtitleScene v1 — Timestamp-Aware Cinematic Subtitles for the Leo Video Engine.

Renders subtitle blocks in the bottom-safe region with active word highlighting,
silence awareness, and fade transitions. Outputs as a transparent CompositeVideoClip
overlay — no background baked in.

Architecture:
    - TimestampCore provides timing intelligence
    - Subtitle grouping logic segments words into display blocks
    - Dual-layer highlight: pre-rendered white + teal clips, opacity-toggled
    - Layout is stable — words never shift when highlighted

Usage:
    from engine.scenes.subtitle_scene import SubtitleScene

    scene = SubtitleScene(
        timestamps=[
            {"word": "AI", "start": 0.0, "end": 0.4},
            {"word": "doesn't", "start": 0.4, "end": 0.8},
            ...
        ],
    )
    scene.render("output/subtitle_scene_v1.mp4")
"""

from __future__ import annotations

import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from moviepy import (
    CompositeVideoClip,
    ImageClip,
    vfx,
)

# ---------------------------------------------------------------------------
# Project-root bootstrap
# ---------------------------------------------------------------------------
_SCENES_DIR = os.path.dirname(os.path.abspath(__file__))
_ENGINE_DIR = os.path.dirname(_SCENES_DIR)
_PROJECT_ROOT = os.path.dirname(_ENGINE_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from config import BRAND
from engine.timing.timestamp_core import TimestampCore
from engine.typography.layout import _load_font

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DEFAULT_FONT = os.path.join(
    _PROJECT_ROOT, "assets", "fonts", "InterDisplay-SemiBold.ttf"
)
_DEFAULT_OUTPUT_DIR = os.path.join(_PROJECT_ROOT, "output")

# Colors
_ACTIVE_COLOR = "#22c58b"    # brand teal
_INACTIVE_COLOR = "#f3f4f6"  # soft white

# Timing
_FADE_DURATION = 0.2         # 200ms fade in/out
_SILENCE_THRESHOLD = 0.5     # seconds
_MAX_BLOCK_DURATION = 2.5    # seconds
_PUNCTUATION_BOUNDARY = re.compile(r"[.?!]$")

# Layout
_DEFAULT_FONT_SIZE = 52
_LETTER_SPACING = 2
_WORD_SPACING = 14
_LINE_SPACING_FACTOR = 1.5


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _hex_to_rgba(h: str, alpha: int = 255) -> Tuple[int, int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha


def _measure_word(
    text: str,
    font: ImageFont.FreeTypeFont,
    letter_spacing: int = 0,
) -> Tuple[int, int]:
    """Measure a single word accounting for letter spacing."""
    if not text:
        return 0, 0

    dummy = Image.new("RGBA", (1, 1))
    draw = ImageDraw.Draw(dummy)

    if letter_spacing == 0:
        bbox = draw.textbbox((0, 0), text, font=font)
        return bbox[2] - bbox[0], bbox[3] - bbox[1]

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
# Subtitle grouping
# ---------------------------------------------------------------------------

def group_subtitles(
    words: List[Dict[str, Any]],
    max_words_per_line: int = 6,
    silence_threshold: float = _SILENCE_THRESHOLD,
    max_block_duration: float = _MAX_BLOCK_DURATION,
) -> List[Dict[str, Any]]:
    """Group normalized words into subtitle display blocks.

    Splitting rules (in priority order):
        1. Silence gap > threshold between consecutive words
        2. Punctuation boundary (word ends with . ? !)
        3. Maximum words per line reached
        4. Block duration exceeds max_block_duration

    Parameters
    ----------
    words : list[dict]
        Normalized word dicts from TimestampCore (must have text, start, end).
    max_words_per_line : int
        Maximum number of words in a single subtitle block.
    silence_threshold : float
        Minimum gap (seconds) between words to force a block split.
    max_block_duration : float
        Maximum duration of a single subtitle block.

    Returns
    -------
    list[dict]
        Each block: {"start", "end", "words": [...], "duration"}.
    """
    if not words:
        return []

    blocks: List[Dict[str, Any]] = []
    current_words: List[Dict[str, Any]] = []

    def _flush():
        if not current_words:
            return
        blocks.append({
            "start": current_words[0]["start"],
            "end": current_words[-1]["end"],
            "words": list(current_words),
            "duration": round(
                current_words[-1]["end"] - current_words[0]["start"], 4
            ),
        })
        current_words.clear()

    for i, word in enumerate(words):
        # --- Silence gap split: gap before this word ---
        if current_words:
            gap = word["start"] - current_words[-1]["end"]
            if gap >= silence_threshold:
                _flush()

        current_words.append(word)

        # --- Max words per line ---
        if len(current_words) >= max_words_per_line:
            _flush()
            continue

        # --- Punctuation boundary ---
        if _PUNCTUATION_BOUNDARY.search(word["text"]):
            _flush()
            continue

        # --- Max block duration ---
        block_dur = word["end"] - current_words[0]["start"]
        if block_dur >= max_block_duration:
            _flush()
            continue

    # Flush remaining words
    _flush()

    return blocks


# ---------------------------------------------------------------------------
# Subtitle layout computation
# ---------------------------------------------------------------------------

def compute_block_layout(
    block: Dict[str, Any],
    font: ImageFont.FreeTypeFont,
    resolution: Tuple[int, int] = (1920, 1080),
    bottom_margin_ratio: float = 0.12,
    max_width_ratio: float = 0.75,
    max_lines: int = 2,
) -> List[Dict[str, Any]]:
    """Compute pixel positions for every word in a subtitle block.

    Words are centered horizontally and positioned above the bottom margin.
    Multi-line support: if a single line exceeds max width, words are split
    across up to `max_lines` lines.

    Returns enriched word dicts with added keys: render_x, render_y,
    render_width, render_height.
    """
    canvas_w, canvas_h = resolution
    max_content_w = int(canvas_w * max_width_ratio)
    bottom_y = int(canvas_h * (1.0 - bottom_margin_ratio))

    # Measure all words
    measured = []
    for w in block["words"]:
        mw, mh = _measure_word(w["text"], font, _LETTER_SPACING)
        measured.append({**w, "render_width": mw, "render_height": mh})

    # Wrap into lines
    lines: List[List[Dict[str, Any]]] = []
    current_line: List[Dict[str, Any]] = []
    current_width = 0

    for mw_dict in measured:
        ww = mw_dict["render_width"]
        needed = ww if not current_line else current_width + _WORD_SPACING + ww

        if needed > max_content_w and current_line:
            lines.append(current_line)
            current_line = [mw_dict]
            current_width = ww
        else:
            current_line.append(mw_dict)
            current_width = needed

    if current_line:
        lines.append(current_line)

    # Limit to max_lines
    lines = lines[:max_lines]

    # Compute positions — bottom-up from the bottom margin
    line_heights = []
    line_widths = []
    for line in lines:
        lh = max(w["render_height"] for w in line) if line else 0
        lw = (
            sum(w["render_width"] for w in line)
            + _WORD_SPACING * max(0, len(line) - 1)
        )
        line_heights.append(lh)
        line_widths.append(lw)

    total_height = sum(line_heights)
    if len(line_heights) > 1:
        total_height += int(line_heights[0] * (_LINE_SPACING_FACTOR - 1.0))

    # Position block so it sits above the bottom margin
    block_top_y = bottom_y - total_height

    positioned: List[Dict[str, Any]] = []
    cur_y = block_top_y

    for line_idx, line in enumerate(lines):
        lw = line_widths[line_idx]
        lh = line_heights[line_idx]

        # Center horizontally
        line_x = (canvas_w - lw) // 2
        cursor_x = line_x

        for w in line:
            w["render_x"] = cursor_x
            w["render_y"] = cur_y
            positioned.append(w)
            cursor_x += w["render_width"] + _WORD_SPACING

        cur_y += int(lh * _LINE_SPACING_FACTOR)

    return positioned


# ---------------------------------------------------------------------------
# SubtitleScene class
# ---------------------------------------------------------------------------

class SubtitleScene:
    """Timestamp-aware cinematic subtitle overlay.

    Parameters
    ----------
    timestamps : list[dict]
        Whisper-compatible word-level timestamps (word, start, end).
    resolution : tuple[int, int]
        Output resolution.
    max_words_per_line : int
        Maximum words per subtitle block.
    bottom_margin_ratio : float
        Vertical safety margin from bottom (fraction of height).
    fps : int
        Output frame rate.
    font_path : str
        Path to .ttf font.
    font_size : int
        Font size in pixels.
    """

    def __init__(
        self,
        timestamps: List[Dict[str, Any]],
        resolution: Tuple[int, int] = (1920, 1080),
        max_words_per_line: int = 6,
        bottom_margin_ratio: float = 0.12,
        fps: int = 30,
        font_path: str = _DEFAULT_FONT,
        font_size: int = _DEFAULT_FONT_SIZE,
    ) -> None:
        self.resolution = resolution
        self.max_words_per_line = max_words_per_line
        self.bottom_margin_ratio = bottom_margin_ratio
        self.fps = fps
        self.font_path = font_path
        self.font_size = font_size

        # --- Step 1: Initialize TimestampCore ---
        self.timestamp_core = TimestampCore(timestamps)
        self.words = self.timestamp_core.words
        self.duration = self.words[-1]["end"]

        # --- Detect silences ---
        self.timestamp_core.detect_silences(threshold=_SILENCE_THRESHOLD)

        # --- Load font ---
        self._font = _load_font(font_path, font_size)

        # --- Step 2: Group into subtitle blocks ---
        self.blocks = group_subtitles(
            self.words,
            max_words_per_line=max_words_per_line,
        )

        # --- Step 3: Compute layout for each block ---
        self._laid_out_blocks: List[List[Dict[str, Any]]] = []
        for block in self.blocks:
            positioned = compute_block_layout(
                block,
                self._font,
                resolution=resolution,
                bottom_margin_ratio=bottom_margin_ratio,
            )
            self._laid_out_blocks.append(positioned)

    # ------------------------------------------------------------------
    # Word image rendering (Pillow)
    # ------------------------------------------------------------------

    def _render_word_image(
        self, text: str, color: str
    ) -> Image.Image:
        """Render a single word as a tight-cropped transparent RGBA image."""
        pad = 4
        w, h = _measure_word(text, self._font, _LETTER_SPACING)
        img_w = w + pad * 2
        img_h = h + pad * 2

        img = Image.new("RGBA", (img_w, img_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        fill = _hex_to_rgba(color)

        cursor_x = pad
        for i, ch in enumerate(text):
            draw.text((cursor_x, pad), ch, font=self._font, fill=fill)
            bbox = draw.textbbox((0, 0), ch, font=self._font)
            ch_w = bbox[2] - bbox[0]
            cursor_x += ch_w + _LETTER_SPACING

        return img

    # ------------------------------------------------------------------
    # Build MoviePy clip
    # ------------------------------------------------------------------

    def build(self) -> CompositeVideoClip:
        """Build and return the composited MoviePy clip.

        Returns a transparent overlay — no background. Each subtitle block
        appears only during its time window. Active words are highlighted
        in brand teal via frame-level image switching.

        Technique: each word has two pre-rendered images (white + teal).
        A VideoClip with make_frame selects the correct image based on
        the current time, avoiding MoviePy's `with_opacity()` limitation.
        """
        from moviepy import VideoClip

        all_clips: List[Any] = []
        pad = 4  # must match _render_word_image

        for block_idx, block in enumerate(self.blocks):
            positioned_words = self._laid_out_blocks[block_idx]
            block_start = block["start"]
            block_end = block["end"]
            block_dur = block_end - block_start

            if block_dur <= 0:
                continue

            for pw in positioned_words:
                word_text = pw["text"]
                word_start = float(pw["start"])
                word_end = float(pw["end"])
                rx = pw["render_x"] - pad
                ry = pw["render_y"] - pad

                # Pre-render both color variants as numpy arrays
                inactive_img = np.array(
                    self._render_word_image(word_text, _INACTIVE_COLOR)
                )
                active_img = np.array(
                    self._render_word_image(word_text, _ACTIVE_COLOR)
                )

                # Build a VideoClip that switches images based on time
                # and handles fade in/out manually via alpha scaling
                def _make_frame_fn(
                    img_inactive, img_active,
                    w_start, w_end, b_start, b_dur,
                    fade_dur,
                ):
                    def _frame(t):
                        abs_t = b_start + t
                        if w_start <= abs_t < w_end:
                            base = img_active.copy().astype(np.float64)
                        else:
                            base = img_inactive.copy().astype(np.float64)

                        # Manual fade in/out on alpha channel
                        fade = 1.0
                        if t < fade_dur and b_dur > 0:
                            fade = min(1.0, t / fade_dur)
                        elif t > b_dur - fade_dur and b_dur > 0:
                            fade = min(1.0, (b_dur - t) / fade_dur)
                        fade = max(0.0, fade)

                        if fade < 1.0:
                            base[:, :, 3] = base[:, :, 3] * fade

                        return base.astype(np.uint8)
                    return _frame

                word_clip = (
                    VideoClip(
                        _make_frame_fn(
                            inactive_img, active_img,
                            word_start, word_end,
                            block_start, block_dur,
                            _FADE_DURATION,
                        ),
                        duration=block_dur,
                    )
                    .with_start(block_start)
                    .with_position((rx, ry))
                )

                all_clips.append(word_clip)

        if not all_clips:
            # Edge case: return an empty transparent clip
            empty = np.zeros(
                (self.resolution[1], self.resolution[0], 4), dtype=np.uint8
            )
            return (
                ImageClip(empty, transparent=True)
                .with_duration(self.duration)
            )

        final = CompositeVideoClip(
            all_clips,
            size=self.resolution,
        ).with_duration(self.duration)

        return final

    # ------------------------------------------------------------------
    # Render to file
    # ------------------------------------------------------------------

    def render(self, output_path: Optional[str] = None) -> str:
        """Render the subtitle overlay to MP4.

        Parameters
        ----------
        output_path : str | None
            Destination file. Defaults to output/subtitle_scene_v1.mp4.
        """
        if output_path is None:
            output_path = os.path.join(
                _DEFAULT_OUTPUT_DIR, "subtitle_scene_v1.mp4"
            )
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        clip = self.build()
        clip.write_videofile(
            output_path,
            fps=self.fps,
            codec="libx264",
            preset="medium",
            ffmpeg_params=["-pix_fmt", "yuv420p"],
            logger="bar",
        )
        return os.path.abspath(output_path)

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"SubtitleScene(words={len(self.words)}, "
            f"blocks={len(self.blocks)}, "
            f"duration={self.duration:.2f}s, "
            f"resolution={self.resolution})"
        )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    timestamps = [
        {"word": "AI", "start": 0.0, "end": 0.4},
        {"word": "doesn't", "start": 0.4, "end": 0.8},
        {"word": "replace", "start": 0.8, "end": 1.2},
        {"word": "creativity.", "start": 1.2, "end": 1.8},
        {"word": "It", "start": 2.6, "end": 2.8},
        {"word": "amplifies", "start": 2.8, "end": 3.4},
        {"word": "it.", "start": 3.4, "end": 3.6},
    ]

    scene = SubtitleScene(timestamps=timestamps)
    print(f"🎬 {scene!r}")

    print("\n📦 Subtitle blocks:")
    for i, block in enumerate(scene.blocks):
        word_texts = " ".join(w["text"] for w in block["words"])
        print(f"  [{i}] {block['start']:.2f}–{block['end']:.2f} "
              f"({block['duration']:.2f}s): {word_texts}")

    out = scene.render()
    print(f"\n✅ Subtitle Scene v1 saved → {out}")
