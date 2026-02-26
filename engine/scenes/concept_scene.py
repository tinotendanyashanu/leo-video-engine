"""
ConceptScene v1 — Timestamp-Aware Word Pulse for the Leo Video Engine.

Renders a word-level typographic scene where each word is an independent
clip that scales subtly (max 1.05×) during its active timestamp window.
Scale uses smooth-step easing and center-corrected positioning to prevent
jitter.

Architecture:
    - TimestampCore provides timing intelligence (not modified here)
    - WordLayout provides spatial positions (not modified here)
    - This module composes them into a MoviePy composite

Usage:
    from engine.scenes.concept_scene import ConceptScene

    scene = ConceptScene(
        lines=["AI doesn't replace", "developers."],
        timestamps=[
            {"word": "AI", "start": 0.0, "end": 0.4},
            {"word": "doesn't", "start": 0.4, "end": 0.8},
            {"word": "replace", "start": 0.8, "end": 1.2},
            {"word": "developers.", "start": 1.2, "end": 1.8},
        ],
    )
    scene.render("output/concept_scene_v1.mp4")
"""

from __future__ import annotations

import os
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
from engine.typography.layout import (
    LayoutConfig,
    WordLayout,
    _load_font,
)
from engine.typography.background import (
    BackgroundConfig,
    CONCEPT_BG_PRESET,
    render_cinematic_background,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _hex_to_rgb(h: str) -> Tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _hex_to_rgba(h: str, alpha: int = 255) -> Tuple[int, int, int, int]:
    r, g, b = _hex_to_rgb(h)
    return r, g, b, alpha


# ---------------------------------------------------------------------------
# Easing
# ---------------------------------------------------------------------------

def ease_in_out(progress: float) -> float:
    """Smooth-step cubic easing — no snapping, no bounce.

    Maps [0, 1] → [0, 1] with zero derivative at both endpoints.
    Formula: 3p² − 2p³  (Hermite interpolation)
    """
    p = max(0.0, min(1.0, progress))
    return 3.0 * p * p - 2.0 * p * p * p


# ---------------------------------------------------------------------------
# Scale logic
# ---------------------------------------------------------------------------

MAX_SCALE = 1.05  # subtle — viewer should feel, not notice


def scale_for_word(t: float, word: Dict[str, Any]) -> float:
    """Return the scale factor for *word* at time *t*.

    Returns 1.0 outside the word's active window.
    During the window, peaks at MAX_SCALE using smooth-step easing.
    """
    if word["duration"] <= 0:
        return 1.0
    if word["start"] <= t <= word["end"]:
        progress = (t - word["start"]) / word["duration"]
        eased = ease_in_out(progress)
        return 1.0 + (MAX_SCALE - 1.0) * eased
    return 1.0


def centered_position(
    word: Dict[str, Any], scale: float
) -> Tuple[float, float]:
    """Compute the corrected position so the word scales around its center.

    Without correction, MoviePy scales from top-left, causing visible jitter.
    """
    new_w = word["width"] * scale
    new_h = word["height"] * scale

    dx = (new_w - word["width"]) / 2.0
    dy = (new_h - word["height"]) / 2.0

    return (word["x"] - dx, word["y"] - dy)


# ---------------------------------------------------------------------------
# Layout config — left-aligned, cinematic
# ---------------------------------------------------------------------------

_CONCEPT_V1_LAYOUT = LayoutConfig(
    max_width_ratio=0.70,
    word_spacing=18,
    line_spacing_factor=1.45,
    letter_spacing=4,
    alignment="left",
    x_offset_ratio=0.15,
    y_offset_ratio=0.45,
    min_orphan_words=2,
)


# ---------------------------------------------------------------------------
# Default paths
# ---------------------------------------------------------------------------

_DEFAULT_FONT = os.path.join(
    _PROJECT_ROOT, "assets", "fonts", "InterDisplay-SemiBold.ttf"
)
_DEFAULT_OUTPUT_DIR = os.path.join(_PROJECT_ROOT, "output")


# ---------------------------------------------------------------------------
# ConceptScene class
# ---------------------------------------------------------------------------

class ConceptScene:
    """Timestamp-aware concept scene — word-level scale pulse.

    Parameters
    ----------
    lines : list[str]
        Text lines to display. Joined for layout computation.
    timestamps : list[dict]
        Whisper-compatible timestamp dicts (word, start, end).
    highlight_words : list[str] | None
        Words to mark as highlighted (reserved for future glow).
    duration : float | None
        Scene duration. Auto-derived from last word end if None.
    resolution : tuple[int, int]
        Output resolution.
    fps : int
        Output frame rate.
    font_path : str
        Path to .ttf font.
    font_size : int
        Font size in pixels.
    """

    def __init__(
        self,
        lines: List[str],
        timestamps: List[Dict[str, Any]],
        highlight_words: Optional[List[str]] = None,
        duration: Optional[float] = None,
        resolution: Tuple[int, int] = (1920, 1080),
        fps: int = 30,
        font_path: str = _DEFAULT_FONT,
        font_size: int = 90,
    ) -> None:
        self.lines = lines
        self.timestamps = timestamps
        self.highlight_words = highlight_words or []
        self.resolution = resolution
        self.fps = fps
        self.font_path = font_path
        self.font_size = font_size

        # --- Step 1: Initialize TimestampCore ---
        self.timestamp_core = TimestampCore(timestamps)

        # --- Duration ---
        if duration is not None:
            self.duration = duration
        else:
            self.duration = self.timestamp_core.words[-1]["end"]

        # --- Step 2: Compute word layout ---
        self._text = " ".join(lines)
        layout_config = LayoutConfig(
            max_width_ratio=_CONCEPT_V1_LAYOUT.max_width_ratio,
            word_spacing=_CONCEPT_V1_LAYOUT.word_spacing,
            line_spacing_factor=_CONCEPT_V1_LAYOUT.line_spacing_factor,
            letter_spacing=_CONCEPT_V1_LAYOUT.letter_spacing,
            alignment=_CONCEPT_V1_LAYOUT.alignment,
            x_offset_ratio=_CONCEPT_V1_LAYOUT.x_offset_ratio,
            y_offset_ratio=_CONCEPT_V1_LAYOUT.y_offset_ratio,
            min_orphan_words=_CONCEPT_V1_LAYOUT.min_orphan_words,
            resolution=self.resolution,
        )

        layout_engine = WordLayout(
            text=self._text,
            glow_keywords=self.highlight_words,
            font_path=self.font_path,
            font_size=self.font_size,
            config=layout_config,
        )
        word_infos = layout_engine.compute()
        self._font = layout_engine.font

        # --- Step 3: Merge layout + timing ---
        layout_dicts = [w.to_dict() for w in word_infos]
        self.words = self.timestamp_core.merge_with_layout(layout_dicts)

    # ------------------------------------------------------------------
    # Word image rendering (Pillow)
    # ------------------------------------------------------------------

    def _render_word_image(self, word: Dict[str, Any]) -> Image.Image:
        """Render a single word as a tight-cropped transparent RGBA image."""
        # Padding to avoid clipping during scale
        pad = 8
        w = word["width"] + pad * 2
        h = word["height"] + pad * 2

        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        text_rgba = _hex_to_rgba(BRAND["text"])

        # Draw with letter spacing
        cursor_x = pad
        letter_spacing = 4
        for i, ch in enumerate(word["text"]):
            draw.text((cursor_x, pad), ch, font=self._font, fill=text_rgba)
            bbox = draw.textbbox((0, 0), ch, font=self._font)
            ch_w = bbox[2] - bbox[0]
            cursor_x += ch_w + letter_spacing

        return img

    # ------------------------------------------------------------------
    # Build MoviePy clip
    # ------------------------------------------------------------------

    def build(self) -> CompositeVideoClip:
        """Build and return the composited MoviePy clip (does not write to disk).

        Returns
        -------
        CompositeVideoClip
            Ready for .write_videofile() or further composition.
        """
        duration = self.duration
        resolution = self.resolution

        # --- Background clip ---
        bg_config = BackgroundConfig(
            base_color=CONCEPT_BG_PRESET.base_color,
            gradient_boost=CONCEPT_BG_PRESET.gradient_boost,
            gradient_power=CONCEPT_BG_PRESET.gradient_power,
            vignette_strength=CONCEPT_BG_PRESET.vignette_strength,
            vignette_power=CONCEPT_BG_PRESET.vignette_power,
            grain_intensity=CONCEPT_BG_PRESET.grain_intensity,
            grain_seed=CONCEPT_BG_PRESET.grain_seed,
        )
        bg_array = render_cinematic_background(bg_config, resolution)
        bg_clip = (
            ImageClip(bg_array)
            .with_duration(duration)
        )

        # --- Per-word clips ---
        word_clips = []
        pad = 8  # must match _render_word_image padding

        for word in self.words:
            img = self._render_word_image(word)
            img_array = np.array(img)

            # Capture word in closure properly
            w = dict(word)  # snapshot

            def _make_scale_fn(wd):
                def _scale(t):
                    return scale_for_word(t, wd)
                return _scale

            def _make_pos_fn(wd, padding):
                def _pos(t):
                    s = scale_for_word(t, wd)
                    cx, cy = centered_position(wd, s)
                    # Adjust for padding offset
                    return (cx - padding, cy - padding)
                return _pos

            clip = (
                ImageClip(img_array, transparent=True)
                .with_duration(duration)
                .resized(_make_scale_fn(w))
                .with_position(_make_pos_fn(w, pad))
            )

            word_clips.append(clip)

        # --- Composite ---
        final = CompositeVideoClip(
            [bg_clip] + word_clips,
            size=resolution,
        ).with_duration(duration)

        # --- Fade in / fade out (250ms each) ---
        final = final.with_effects([
            vfx.FadeIn(0.25),
            vfx.FadeOut(0.25),
        ])

        return final

    # ------------------------------------------------------------------
    # Render to file
    # ------------------------------------------------------------------

    def render(self, output_path: Optional[str] = None) -> str:
        """Render the scene to MP4 and return the output path.

        Parameters
        ----------
        output_path : str | None
            Destination file. Defaults to output/concept_scene_v1.mp4.
        """
        if output_path is None:
            output_path = os.path.join(_DEFAULT_OUTPUT_DIR, "concept_scene_v1.mp4")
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
            f"ConceptScene(words={len(self.words)}, "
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
        {"word": "developers.", "start": 1.2, "end": 1.8},
    ]

    scene = ConceptScene(
        lines=["AI doesn't replace", "developers."],
        timestamps=timestamps,
    )
    print(f"🎬 {scene!r}")
    print(f"\n📝 Merged words:")
    for w in scene.words:
        print(f"  [{w['id']}] '{w['text']}' "
              f"({w['x']}, {w['y']}) {w['width']}×{w['height']} "
              f"⏱ {w['start']:.2f}–{w['end']:.2f}")

    out = scene.render()
    print(f"\n✅ Concept Scene v1 saved → {out}")
