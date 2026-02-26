"""
Glow Engine — Cinematic text renderer with soft neon glow effects.

Produces transparent RGBA PNGs with multi-pass Gaussian glow behind
crisp anti-aliased text. All defaults pull from config.BRAND so every
render stays on-brand without extra arguments.

Usage:
    from engine.glow_engine import render_glow_text

    path = render_glow_text("Hello World", font_path="assets/fonts/Inter-Bold.ttf")
"""

from __future__ import annotations

import os
import sys
from typing import Tuple

from PIL import Image, ImageDraw, ImageFilter, ImageFont
import numpy as np

# ---------------------------------------------------------------------------
# Resolve project root so imports work regardless of cwd
# ---------------------------------------------------------------------------
_ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_ENGINE_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from config import BRAND

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _hex_to_rgba(hex_color: str, alpha: int = 255) -> Tuple[int, int, int, int]:
    """Convert a hex color string (e.g. '#22c58b') to an RGBA tuple."""
    hex_color = hex_color.lstrip("#")
    if len(hex_color) == 6:
        r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    elif len(hex_color) == 8:
        r, g, b, alpha = (
            int(hex_color[0:2], 16),
            int(hex_color[2:4], 16),
            int(hex_color[4:6], 16),
            int(hex_color[6:8], 16),
        )
    else:
        raise ValueError(f"Invalid hex color: #{hex_color}")
    return (r, g, b, alpha)


def _load_font(font_path: str | None, font_size: int) -> ImageFont.FreeTypeFont:
    """Load a TrueType font, falling back to Pillow's default if path is None."""
    if font_path and os.path.isfile(font_path):
        return ImageFont.truetype(font_path, font_size)

    # Try common system fonts as fallback
    fallbacks = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    ]
    for fb in fallbacks:
        if os.path.isfile(fb):
            return ImageFont.truetype(fb, font_size)

    # Last resort — Pillow built-in bitmap font (no scaling)
    return ImageFont.load_default()


def _measure_text(
    text: str, font: ImageFont.FreeTypeFont
) -> Tuple[int, int]:
    """Return (width, height) of *text* rendered with *font*."""
    dummy = Image.new("RGBA", (1, 1))
    draw = ImageDraw.Draw(dummy)
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


# ---------------------------------------------------------------------------
# Core renderer
# ---------------------------------------------------------------------------

def render_glow_text(
    text: str,
    font_path: str | None = None,
    font_size: int = 120,
    text_color: str | Tuple[int, ...] | None = None,
    glow_color: str | Tuple[int, ...] | None = None,
    bg_color: str | Tuple[int, ...] | None = None,
    padding: int = 100,
    glow_radius: int = 25,
    glow_passes: int = 3,
    glow_intensity: float = 1.0,
    output_path: str = "output.png",
    canvas_size: Tuple[int, int] | None = None,
) -> str:
    """Render *text* with a cinematic neon glow and save as a transparent PNG.

    Parameters
    ----------
    text : str
        The string to render.
    font_path : str | None
        Path to a .ttf / .otf font file. Falls back to system fonts.
    font_size : int
        Font size in pixels.
    text_color : str | tuple | None
        Foreground color (hex or RGBA tuple). Defaults to ``BRAND["text"]``.
    glow_color : str | tuple | None
        Glow color (hex or RGBA tuple). Defaults to ``BRAND["primary"]``.
    bg_color : str | tuple | None
        Optional background fill. ``None`` keeps full transparency.
        Use ``BRAND["background"]`` for a solid dark backdrop.
    padding : int
        Pixel padding around the text bounding box.
    glow_radius : int
        Gaussian blur radius per pass — larger = wider, softer glow.
    glow_passes : int
        Number of blur iterations — more passes = richer bloom.
    glow_intensity : float
        Multiplier (0.0–2.0) applied to glow alpha for brightness control.
    output_path : str
        Destination file path for the rendered PNG.
    canvas_size : tuple[int, int] | None
        Force a fixed (width, height) canvas; text is centered.

    Returns
    -------
    str
        The absolute path to the saved image.
    """
    # --- Resolve colors from BRAND defaults --------------------------------
    if isinstance(text_color, str):
        text_color = _hex_to_rgba(text_color)
    elif text_color is None:
        text_color = _hex_to_rgba(BRAND["text"])

    if isinstance(glow_color, str):
        glow_color = _hex_to_rgba(glow_color)
    elif glow_color is None:
        glow_color = _hex_to_rgba(BRAND["primary"])

    if isinstance(bg_color, str):
        bg_color = _hex_to_rgba(bg_color)

    # --- Load font & measure text ------------------------------------------
    font = _load_font(font_path, font_size)
    text_w, text_h = _measure_text(text, font)

    if canvas_size:
        width, height = canvas_size
    else:
        width = text_w + padding * 2
        height = text_h + padding * 2

    # Center the text on the canvas
    text_x = (width - text_w) // 2
    text_y = (height - text_h) // 2

    # --- Background layer --------------------------------------------------
    if bg_color:
        base = Image.new("RGBA", (width, height), bg_color)
    else:
        base = Image.new("RGBA", (width, height), (0, 0, 0, 0))

    # --- Glow layer --------------------------------------------------------
    glow_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    glow_draw = ImageDraw.Draw(glow_layer)
    glow_draw.text((text_x, text_y), text, font=font, fill=glow_color)

    # Multi-pass Gaussian blur for a rich, cinematic bloom
    for _ in range(glow_passes):
        glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=glow_radius))

    # Intensity control via numpy alpha manipulation
    if glow_intensity != 1.0:
        glow_arr = np.array(glow_layer, dtype=np.float32)
        glow_arr[:, :, 3] = np.clip(glow_arr[:, :, 3] * glow_intensity, 0, 255)
        glow_layer = Image.fromarray(glow_arr.astype(np.uint8), "RGBA")

    # --- Composite ---------------------------------------------------------
    base = Image.alpha_composite(base, glow_layer)

    # Sharp foreground text on top
    text_draw = ImageDraw.Draw(base)
    text_draw.text((text_x, text_y), text, font=font, fill=text_color)

    # --- Save --------------------------------------------------------------
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    base.save(output_path, "PNG")
    return os.path.abspath(output_path)


# ---------------------------------------------------------------------------
# Convenience wrappers
# ---------------------------------------------------------------------------

def render_title(text: str, output_path: str = "title.png", **kwargs) -> str:
    """Render a large title with generous glow — ideal for intro/hook scenes."""
    defaults = dict(
        font_size=160,
        glow_radius=35,
        glow_passes=4,
        glow_intensity=1.3,
        padding=140,
    )
    defaults.update(kwargs)
    return render_glow_text(text, output_path=output_path, **defaults)


def render_subtitle(text: str, output_path: str = "subtitle.png", **kwargs) -> str:
    """Render smaller, subtler glowing text — perfect for captions & labels."""
    defaults = dict(
        font_size=64,
        glow_radius=12,
        glow_passes=2,
        glow_intensity=0.7,
        padding=60,
    )
    defaults.update(kwargs)
    return render_glow_text(text, output_path=output_path, **defaults)


def render_accent(
    text: str, output_path: str = "accent.png", **kwargs
) -> str:
    """Render text with the secondary (blue) brand glow."""
    defaults = dict(glow_color=BRAND["secondary"])
    defaults.update(kwargs)
    return render_glow_text(text, output_path=output_path, **defaults)


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    out = render_glow_text(
        "Leo Video Engine",
        output_path=os.path.join(_PROJECT_ROOT, "output", "glow_test.png"),
        bg_color=BRAND["background"],
    )
    print(f"✅  Glow render saved → {out}")
