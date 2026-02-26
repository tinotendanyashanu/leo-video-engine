"""
ConceptScene — Premium cinematic concept scene for the Leo Video Engine.

Renders a word-level typographic concept display with:
  • Left-aligned cinematic layout
  • Per-word selective glow (subtle emission)
  • Cinematic background (radial gradient + vignette + grain)
  • Per-frame motion compositing (ease-out zoom, fade in/out)

This scene consumes the shared typography infrastructure, making it
reusable for subtitle timing, timestamp-based highlights, and future
diagram overlays.

Usage:
    from engine.scenes.concept import ConceptScene

    scene = ConceptScene(
        text="AI amplifies human potential when guided with intention and clarity",
        glow_keywords=["amplifies", "intention"],
        duration=6.0,
    )
    scene.render("output/concept_scene.mp4")

    # Access word-level data for downstream use
    words = scene.get_word_layout()
    for w in words:
        print(w.to_dict())
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from moviepy import VideoClip

# ---------------------------------------------------------------------------
# Project-root bootstrap
# ---------------------------------------------------------------------------
_SCENES_DIR = os.path.dirname(os.path.abspath(__file__))
_ENGINE_DIR = os.path.dirname(_SCENES_DIR)
_PROJECT_ROOT = os.path.dirname(_ENGINE_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from config import BRAND
from engine.typography.layout import (
    WordInfo,
    WordLayout,
    LayoutConfig,
    CONCEPT_LAYOUT_CONFIG,
    _load_font,
    _measure_word,
)
from engine.typography.glow import (
    GlowConfig,
    CONCEPT_GLOW_PRESET,
    render_word_glow,
    _draw_word_with_spacing,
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
# Default paths
# ---------------------------------------------------------------------------
_DEFAULT_FONT = os.path.join(
    _PROJECT_ROOT, "assets", "fonts", "InterDisplay-SemiBold.ttf"
)
_DEFAULT_OUTPUT_DIR = os.path.join(_PROJECT_ROOT, "output")


# ---------------------------------------------------------------------------
# ConceptScene class
# ---------------------------------------------------------------------------

@dataclass
class ConceptScene:
    """Premium cinematic concept scene — word-level typography engine.

    Parameters
    ----------
    text : str
        The concept text to render. Will be smart-wrapped into lines.
    glow_keywords : list[str]
        Words that receive the subtle glow effect.
    duration : float
        Scene length in seconds (5–8 recommended).
    resolution : tuple[int, int]
        Output resolution.
    fps : int
        Output frame rate.
    font_path : str
        Path to .ttf font file.
    font_size : int
        Font size in pixels (~90 for concept, confident not dramatic).
    letter_spacing : int
        Extra horizontal pixels between characters.
    text_color : str
        Hex color for foreground text.
    bg_config : BackgroundConfig
        Cinematic background configuration.
    glow_config : GlowConfig
        Word glow configuration.
    layout_config : LayoutConfig
        Word layout and positioning configuration.
    max_zoom : float
        Maximum zoom factor (proportion, e.g. 0.01 = 1 %).
    fade_in : float
        Fade-in duration in seconds.
    fade_out : float
        Fade-out duration in seconds.
    """

    text: str = "AI amplifies human potential when guided with intention and clarity"
    glow_keywords: List[str] = field(default_factory=lambda: ["amplifies", "intention"])
    duration: float = 6.0
    resolution: Tuple[int, int] = (1920, 1080)
    fps: int = 30
    font_path: str = _DEFAULT_FONT
    font_size: int = 90
    letter_spacing: int = 4
    text_color: str = field(default_factory=lambda: BRAND["text"])
    bg_config: BackgroundConfig = field(default_factory=lambda: BackgroundConfig(
        **{k: getattr(CONCEPT_BG_PRESET, k) for k in CONCEPT_BG_PRESET.__dataclass_fields__}
    ))
    glow_config: GlowConfig = field(default_factory=lambda: GlowConfig(
        layers=list(CONCEPT_GLOW_PRESET.layers),
        color=CONCEPT_GLOW_PRESET.color,
        intensity=CONCEPT_GLOW_PRESET.intensity,
    ))
    layout_config: LayoutConfig = field(default_factory=lambda: LayoutConfig(
        **{k: getattr(CONCEPT_LAYOUT_CONFIG, k) for k in CONCEPT_LAYOUT_CONFIG.__dataclass_fields__}
    ))
    max_zoom: float = 0.01  # 1% — subtle, intelligent
    fade_in: float = 0.25
    fade_out: float = 0.25

    # ── internal caches ────────────────────────────────────────────────
    _bg_array: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _text_layer: Optional[Image.Image] = field(default=None, init=False, repr=False)
    _glow_layer: Optional[Image.Image] = field(default=None, init=False, repr=False)
    _word_layout: Optional[List[WordInfo]] = field(default=None, init=False, repr=False)
    _font: Optional[ImageFont.FreeTypeFont] = field(default=None, init=False, repr=False)

    # ── public API ─────────────────────────────────────────────────────

    def render(self, output_path: str | None = None) -> str:
        """Render the full concept scene to MP4.

        Returns the absolute path to the written file.
        """
        self._build_layers()

        if output_path is None:
            output_path = os.path.join(_DEFAULT_OUTPUT_DIR, "concept_scene.mp4")
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        def make_frame(t: float) -> np.ndarray:
            frame = self._compose_frame(t)
            return np.array(frame)[:, :, :3]  # RGB for MoviePy

        clip = VideoClip(make_frame, duration=self.duration)
        clip = clip.with_fps(self.fps)

        clip.write_videofile(
            output_path,
            fps=self.fps,
            codec="libx264",
            preset="medium",
            ffmpeg_params=["-pix_fmt", "yuv420p"],
            logger="bar",
        )
        return os.path.abspath(output_path)

    def render_frame(self, t: float) -> Image.Image:
        """Render a single frame at time *t* (seconds).

        Returns an RGBA PIL Image — useful for previews and tests.
        """
        self._build_layers()
        return self._compose_frame(t)

    def get_word_layout(self) -> List[WordInfo]:
        """Return the word-level layout metadata.

        Each ``WordInfo`` contains text, x, y, width, height,
        line_index, and highlight flag — ready for subtitle timing
        or timestamp integration.
        """
        self._build_layers()
        assert self._word_layout is not None
        return self._word_layout

    def get_word_layout_dicts(self) -> List[dict]:
        """Return word layout as plain dicts (for JSON export)."""
        return [w.to_dict() for w in self.get_word_layout()]

    # ── layer construction ─────────────────────────────────────────────

    def _build_layers(self) -> None:
        """Pre-build static layers (background, text, glow).

        Called once; subsequent frames reuse these layers with motion.
        """
        if self._bg_array is not None:
            return  # already built

        # Ensure layout config has correct resolution
        self.layout_config.resolution = self.resolution

        # 1. Background
        self._bg_array = render_cinematic_background(
            self.bg_config, self.resolution
        )

        # 2. Layout — compute word positions
        layout_engine = WordLayout(
            text=self.text,
            glow_keywords=self.glow_keywords,
            font_path=self.font_path,
            font_size=self.font_size,
            config=self.layout_config,
        )
        self._word_layout = layout_engine.compute()
        self._font = layout_engine.font

        # 3. Text layer — render all words
        self._text_layer = self._render_text_layer()

        # 4. Glow layer — render highlighted words
        self._glow_layer = render_word_glow(
            self._word_layout,
            self.glow_config,
            self.resolution,
            self._font,
            self.letter_spacing,
        )

    def _render_text_layer(self) -> Image.Image:
        """Render all words onto a transparent RGBA canvas."""
        w, h = self.resolution
        text_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(text_layer)
        text_rgba = _hex_to_rgba(self.text_color)

        for word in self._word_layout:
            _draw_word_with_spacing(
                draw,
                word.text,
                word.x,
                word.y,
                self._font,
                text_rgba,
                self.letter_spacing,
            )

        return text_layer

    # ── per-frame compositing ──────────────────────────────────────────

    @staticmethod
    def _ease_out_cubic(t: float) -> float:
        """Ease-out cubic curve — fast start, gentle stop."""
        return 1.0 - (1.0 - t) ** 3

    def _compose_frame(self, t: float) -> Image.Image:
        """Composite a single frame at time *t* seconds.

        Pipeline:
        1. Start with cinematic background (static, no zoom).
        2. Apply ease-out cubic zoom to glow + text layers.
        3. Composite: bg → glow → text.
        4. Apply fade-in / fade-out opacity.
        """
        w, h = self.resolution
        dur = self.duration

        # ── Background (static) ────────────────────────────────────────
        bg = Image.fromarray(self._bg_array, "RGB").convert("RGBA")

        # ── Zoom factor ────────────────────────────────────────────────
        progress = self._ease_out_cubic(t / dur) if dur > 0 else 0.0
        scale = 1.0 + self.max_zoom * progress

        # ── Scale glow + text together ─────────────────────────────────
        def _zoom(layer: Image.Image) -> Image.Image:
            if abs(scale - 1.0) < 1e-6:
                return layer
            new_w = int(w * scale)
            new_h = int(h * scale)
            zoomed = layer.resize((new_w, new_h), Image.LANCZOS)
            # Crop back to canvas from center
            left = (new_w - w) // 2
            top = (new_h - h) // 2
            return zoomed.crop((left, top, left + w, top + h))

        glow_z = _zoom(self._glow_layer)
        text_z = _zoom(self._text_layer)

        # ── Composite layers ───────────────────────────────────────────
        frame = Image.alpha_composite(bg, glow_z)
        frame = Image.alpha_composite(frame, text_z)

        # ── Fade in / out ──────────────────────────────────────────────
        opacity = 1.0
        if self.fade_in > 0 and t < self.fade_in:
            opacity = t / self.fade_in
        elif self.fade_out > 0 and t > dur - self.fade_out:
            opacity = (dur - t) / self.fade_out
        opacity = max(0.0, min(1.0, opacity))

        if opacity < 1.0:
            base_fill = Image.new("RGBA", (w, h), _hex_to_rgba(self.bg_config.base_color))
            frame_arr = np.array(frame, dtype=np.float64)
            base_arr = np.array(base_fill, dtype=np.float64)
            blended = base_arr + (frame_arr - base_arr) * opacity
            frame = Image.fromarray(
                np.clip(blended, 0, 255).astype(np.uint8), "RGBA"
            )

        return frame

    # ── string repr ────────────────────────────────────────────────────

    def __repr__(self) -> str:
        kw = ", ".join(self.glow_keywords) if self.glow_keywords else "none"
        return (
            f"ConceptScene(text='{self.text[:40]}...', "
            f"glow=[{kw}], "
            f"duration={self.duration}s, "
            f"resolution={self.resolution})"
        )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Render a premium concept scene")
    parser.add_argument(
        "--text",
        default="AI amplifies human potential when guided with intention and clarity",
        help="Concept text to render",
    )
    parser.add_argument(
        "--glow", nargs="*", default=["amplifies", "intention"],
        help="Keywords to apply glow to",
    )
    parser.add_argument("--duration", type=float, default=6.0)
    parser.add_argument("--output", default=None, help="Output MP4 path")
    args = parser.parse_args()

    scene = ConceptScene(
        text=args.text,
        glow_keywords=args.glow,
        duration=args.duration,
    )
    out = scene.render(args.output)

    # Print word layout for verification
    print("\n📐 Word Layout:")
    for w in scene.get_word_layout():
        marker = "🟢" if w.highlight else "  "
        print(f"  {marker} L{w.line_index} | '{w.text}' @ ({w.x}, {w.y}) "
              f"{w.width}×{w.height}")

    print(f"\n✅  Concept scene saved → {out}")
