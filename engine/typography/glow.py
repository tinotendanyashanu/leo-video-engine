"""
Word-Level Glow Engine — Selective keyword glow for the Leo Video Engine.

Renders multi-layer Gaussian glow effects on individual words, controlled
by the ``highlight`` flag in ``WordInfo`` objects. Each glow layer uses
independent blur radius and opacity for a realistic emission aesthetic.

Usage:
    from engine.typography.glow import render_word_glow, CONCEPT_GLOW_PRESET

    glow_image = render_word_glow(word_infos, CONCEPT_GLOW_PRESET, (1920, 1080), font)
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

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
# Helpers
# ---------------------------------------------------------------------------

def _hex_to_rgba(h: str, alpha: int = 255) -> Tuple[int, int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class GlowLayer:
    """One pass of the multi-layer glow stack.

    Attributes
    ----------
    blur_radius : int
        Gaussian blur radius for this pass.
    opacity : float
        Alpha multiplier (0.0–1.0) applied after blur.
    """
    blur_radius: int
    opacity: float


@dataclass
class GlowConfig:
    """Complete glow configuration.

    Attributes
    ----------
    layers : list[GlowLayer]
        Stack of glow passes, innermost (tightest) first.
    color : str
        Hex color for the glow emission.
    intensity : float
        Global intensity multiplier applied on top of per-layer opacity.
        1.0 = natural, <1.0 = subdued, >1.0 = boosted.
    """
    layers: List[GlowLayer] = field(default_factory=list)
    color: str = field(default_factory=lambda: BRAND["primary"])
    intensity: float = 1.0


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------

CONCEPT_GLOW_PRESET = GlowConfig(
    layers=[
        GlowLayer(blur_radius=3, opacity=0.55),
        GlowLayer(blur_radius=8, opacity=0.30),
        GlowLayer(blur_radius=18, opacity=0.12),
    ],
    color=BRAND["primary"],
    intensity=0.85,  # subtle — emission, not fog
)

HOOK_GLOW_PRESET = GlowConfig(
    layers=[
        GlowLayer(blur_radius=4, opacity=0.80),
        GlowLayer(blur_radius=12, opacity=0.45),
        GlowLayer(blur_radius=28, opacity=0.18),
    ],
    color=BRAND["primary"],
    intensity=1.0,  # full drama for hook scenes
)


# ---------------------------------------------------------------------------
# Text drawing with letter spacing
# ---------------------------------------------------------------------------

def _draw_word_with_spacing(
    draw: ImageDraw.ImageDraw,
    text: str,
    x: int,
    y: int,
    font: ImageFont.FreeTypeFont,
    fill: Tuple[int, int, int, int],
    letter_spacing: int = 0,
) -> None:
    """Draw a word character-by-character with custom letter spacing."""
    if letter_spacing == 0:
        draw.text((x, y), text, font=font, fill=fill)
        return

    cursor = x
    for i, ch in enumerate(text):
        draw.text((cursor, y), ch, font=font, fill=fill)
        bbox = draw.textbbox((0, 0), ch, font=font)
        ch_w = bbox[2] - bbox[0]
        cursor += ch_w + letter_spacing


# ---------------------------------------------------------------------------
# Core glow renderer
# ---------------------------------------------------------------------------

def render_word_glow(
    words: list,
    config: GlowConfig,
    resolution: Tuple[int, int],
    font: ImageFont.FreeTypeFont,
    letter_spacing: int = 0,
) -> Image.Image:
    """Render multi-layer glow for highlighted words.

    Parameters
    ----------
    words : list[WordInfo]
        Word layout from ``WordLayout.compute()``. Only words with
        ``highlight=True`` receive glow.
    config : GlowConfig
        Glow layer stack and color configuration.
    resolution : tuple[int, int]
        Canvas size (width, height).
    font : ImageFont.FreeTypeFont
        Font used for rendering the glow text shapes.
    letter_spacing : int
        Extra character spacing matching the layout engine.

    Returns
    -------
    PIL.Image.Image
        RGBA image with composited glow layers. Transparent where no glow.
    """
    w, h = resolution
    glow_rgba = _hex_to_rgba(config.color)
    composite = Image.new("RGBA", (w, h), (0, 0, 0, 0))

    # Filter to highlighted words only
    glow_words = [word for word in words if word.highlight]
    if not glow_words:
        return composite

    for gl in config.layers:
        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        layer_draw = ImageDraw.Draw(layer)

        for word in glow_words:
            _draw_word_with_spacing(
                layer_draw,
                word.text,
                word.x,
                word.y,
                font,
                glow_rgba,
                letter_spacing,
            )

        # Multi-pass Gaussian blur
        layer = layer.filter(ImageFilter.GaussianBlur(radius=gl.blur_radius))

        # Scale alpha by layer opacity × global intensity
        effective_opacity = gl.opacity * config.intensity
        if effective_opacity != 1.0:
            arr = np.array(layer, dtype=np.float64)
            arr[:, :, 3] = np.clip(arr[:, :, 3] * effective_opacity, 0, 255)
            layer = Image.fromarray(arr.astype(np.uint8), "RGBA")

        composite = Image.alpha_composite(composite, layer)

    return composite


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from engine.typography.layout import WordLayout

    layout = WordLayout(
        text="AI amplifies human potential when guided with intention and clarity",
        glow_keywords=["amplifies", "intention"],
        font_path=os.path.join(_PROJECT_ROOT, "assets", "fonts", "InterDisplay-SemiBold.ttf"),
        font_size=90,
    )
    words = layout.compute()

    glow_img = render_word_glow(
        words, CONCEPT_GLOW_PRESET, (1920, 1080), layout.font, letter_spacing=4,
    )

    out = os.path.join(_PROJECT_ROOT, "output", "glow_word_test.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    glow_img.save(out, "PNG")
    print(f"✅  Word glow test saved → {out}")
