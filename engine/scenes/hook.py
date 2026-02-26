"""
HookScene — Premium cinematic hook scene for the Leo Video Engine.

Renders a two-line typographic hook with layered glow physics, cinematic
background (radial gradient + vignette + film grain), and per-frame
motion compositing (ease-out cubic zoom, fade in/out).

Usage:
    from engine.scenes.hook import HookScene

    scene = HookScene(
        lines=["AI Is Not", "Replacing You."],
        glow_keywords=["Not", "Replacing"],
        duration=5.0,
    )
    scene.render("output/hook_scene.mp4")
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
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

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
_DEFAULT_FONT = os.path.join(
    _PROJECT_ROOT, "assets", "fonts", "InterDisplay-Bold.ttf"
)
_DEFAULT_OUTPUT_DIR = os.path.join(_PROJECT_ROOT, "output")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _hex_to_rgb(h: str) -> Tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _hex_to_rgba(h: str, alpha: int = 255) -> Tuple[int, int, int, int]:
    r, g, b = _hex_to_rgb(h)
    return r, g, b, alpha


def _load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    if path and os.path.isfile(path):
        return ImageFont.truetype(path, size)
    fallbacks = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for fb in fallbacks:
        if os.path.isfile(fb):
            return ImageFont.truetype(fb, size)
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Glow layer configuration
# ---------------------------------------------------------------------------

@dataclass
class GlowLayer:
    """One pass of the multi-layer glow stack."""
    blur_radius: int
    opacity: float  # 0.0 – 1.0


DEFAULT_GLOW_LAYERS: List[GlowLayer] = [
    GlowLayer(blur_radius=4, opacity=0.80),
    GlowLayer(blur_radius=12, opacity=0.45),
    GlowLayer(blur_radius=28, opacity=0.18),
]


# ---------------------------------------------------------------------------
# HookScene class
# ---------------------------------------------------------------------------

@dataclass
class HookScene:
    """Premium cinematic hook scene.

    Parameters
    ----------
    lines : list[str]
        Text lines (typically two). Second line renders slightly larger.
    glow_keywords : list[str]
        Words that receive the layered glow effect.
    duration : float
        Scene length in seconds (4–6 recommended).
    resolution : tuple[int, int]
        Output resolution.
    fps : int
        Output frame rate.
    font_path : str
        Path to a .ttf font file.
    base_font_size : int
        Font size for the first line; second line is ~6 % larger.
    letter_spacing : int
        Extra horizontal pixels between characters.
    glow_color : str
        Hex color for keyword glow.
    text_color : str
        Hex color for foreground text.
    bg_color : str
        Hex base background color.
    glow_layers : list[GlowLayer]
        Multi-layer glow configuration.
    max_zoom : float
        Maximum zoom factor (proportion, e.g. 0.015 = 1.5 %).
    fade_in : float
        Fade-in duration in seconds.
    fade_out : float
        Fade-out duration in seconds.
    grain_intensity : float
        Film grain strength (0.0–1.0, maps to ~0–10 % noise).
    """

    lines: List[str] = field(default_factory=lambda: ["AI Is Not", "Replacing You."])
    glow_keywords: List[str] = field(default_factory=lambda: ["Not", "Replacing"])
    duration: float = 5.0
    resolution: Tuple[int, int] = (1920, 1080)
    fps: int = 30
    font_path: str = _DEFAULT_FONT
    base_font_size: int = 110
    letter_spacing: int = 3
    glow_color: str = field(default_factory=lambda: BRAND["primary"])
    text_color: str = field(default_factory=lambda: BRAND["text"])
    bg_color: str = field(default_factory=lambda: BRAND["background"])
    glow_layers: List[GlowLayer] = field(default_factory=lambda: list(DEFAULT_GLOW_LAYERS))
    max_zoom: float = 0.015
    fade_in: float = 0.25
    fade_out: float = 0.25
    grain_intensity: float = 0.03
    text_vertical_bias: float = 0.42  # 0.0 = top, 0.5 = center, 1.0 = bottom

    # ── internal caches ────────────────────────────────────────────────
    _bg_array: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _text_layer: Optional[Image.Image] = field(default=None, init=False, repr=False)
    _glow_composite: Optional[Image.Image] = field(default=None, init=False, repr=False)

    # ── public API ─────────────────────────────────────────────────────

    def render(self, output_path: str | None = None) -> str:
        """Render the full hook scene to MP4.

        Returns the absolute path to the written file.
        """
        self._build_layers()

        if output_path is None:
            output_path = os.path.join(_DEFAULT_OUTPUT_DIR, "hook_scene.mp4")
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        w, h = self.resolution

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
        """Render a single frame at time *t* (seconds). Returns RGBA PIL Image."""
        self._build_layers()
        return self._compose_frame(t)

    # ── background ─────────────────────────────────────────────────────

    def _render_background(self) -> np.ndarray:
        """Generate cinematic background: radial gradient + vignette + grain.

        Returns an (H, W, 3) uint8 NumPy array.
        """
        w, h = self.resolution
        base_rgb = np.array(_hex_to_rgb(self.bg_color), dtype=np.float64)

        # -- radial gradient (center ~8 % lighter) --------------------------
        cy, cx = h / 2, w / 2
        # Normalised distance from center (0–1) using an elliptical falloff
        Y, X = np.ogrid[0:h, 0:w]
        dist = np.sqrt(((X - cx) / (w * 0.55)) ** 2 + ((Y - cy) / (h * 0.55)) ** 2)
        dist = np.clip(dist, 0.0, 1.0)

        # Smooth falloff: center gets a bump, edges stay at base
        gradient_factor = 1.0 + 0.08 * (1.0 - dist ** 1.6)
        bg = base_rgb[None, None, :] * gradient_factor[:, :, None]

        # -- vignette (darken corners) --------------------------------------
        vig_dist = np.sqrt(((X - cx) / (w * 0.48)) ** 2 + ((Y - cy) / (h * 0.48)) ** 2)
        vig_dist = np.clip(vig_dist, 0.0, 1.5)
        vignette = 1.0 - 0.35 * (vig_dist ** 2.2)
        vignette = np.clip(vignette, 0.0, 1.0)
        bg *= vignette[:, :, None]

        # -- film grain (additive monochromatic noise) ----------------------
        rng = np.random.default_rng(42)  # deterministic for consistency
        noise = rng.standard_normal((h, w)) * (255 * self.grain_intensity)
        bg += noise[:, :, None]

        return np.clip(bg, 0, 255).astype(np.uint8)

    # ── typography ─────────────────────────────────────────────────────

    def _measure_text_with_spacing(
        self, text: str, font: ImageFont.FreeTypeFont
    ) -> Tuple[int, int]:
        """Measure text width accounting for letter spacing, plus height."""
        if not text:
            return 0, 0

        dummy = Image.new("RGBA", (1, 1))
        draw = ImageDraw.Draw(dummy)

        total_w = 0
        max_h = 0
        for i, ch in enumerate(text):
            bbox = draw.textbbox((0, 0), ch, font=font)
            ch_w = bbox[2] - bbox[0]
            ch_h = bbox[3] - bbox[1]
            total_w += ch_w
            if i < len(text) - 1:
                total_w += self.letter_spacing
            max_h = max(max_h, ch_h)
        return total_w, max_h

    def _draw_text_with_spacing(
        self,
        draw: ImageDraw.ImageDraw,
        text: str,
        x: int,
        y: int,
        font: ImageFont.FreeTypeFont,
        fill: Tuple[int, int, int, int],
    ) -> None:
        """Draw text character-by-character with letter spacing."""
        cursor = x
        for i, ch in enumerate(text):
            draw.text((cursor, y), ch, font=font, fill=fill)
            bbox = draw.textbbox((0, 0), ch, font=font)
            ch_w = bbox[2] - bbox[0]
            cursor += ch_w + self.letter_spacing

    def _render_text_layout(self) -> Tuple[Image.Image, List[dict]]:
        """Render multi-line text and return (text_layer, word_positions).

        ``word_positions`` is a list of dicts with keys:
        ``word``, ``x``, ``y``, ``font``, ``font_size`` — used by the glow
        renderer to target individual keywords.
        """
        w, h = self.resolution
        text_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(text_layer)

        text_rgba = _hex_to_rgba(self.text_color)

        line_spacing_factor = 1.35
        size_bump = 1.06  # second line is 6 % larger

        word_positions: List[dict] = []

        # --- Compute line metrics ------------------------------------------
        line_fonts = []
        line_sizes = []
        line_heights = []
        line_widths = []

        for idx, line in enumerate(self.lines):
            sz = int(self.base_font_size * (size_bump if idx > 0 else 1.0))
            font = _load_font(self.font_path, sz)
            lw, lh = self._measure_text_with_spacing(line, font)
            line_fonts.append(font)
            line_sizes.append(sz)
            line_widths.append(lw)
            line_heights.append(lh)

        # Total text block height
        total_h = 0
        for i, lh in enumerate(line_heights):
            total_h += lh
            if i < len(line_heights) - 1:
                total_h += int(line_heights[i] * (line_spacing_factor - 1.0))

        # Vertical start — biased above center
        start_y = int(h * self.text_vertical_bias - total_h / 2)
        start_y = max(start_y, 80)  # safe margin

        # --- Draw each line ------------------------------------------------
        cur_y = start_y
        for idx, line in enumerate(self.lines):
            font = line_fonts[idx]
            lw = line_widths[idx]
            lh = line_heights[idx]
            line_x = (w - lw) // 2  # center

            # Track word positions for glow targeting
            words = line.split(" ")
            cursor_x = line_x
            for wi, word in enumerate(words):
                ww, wh = self._measure_text_with_spacing(word, font)
                word_positions.append({
                    "word": word,
                    "x": cursor_x,
                    "y": cur_y,
                    "w": ww,
                    "h": wh,
                    "font": font,
                    "font_size": line_sizes[idx],
                })
                # Draw the word
                self._draw_text_with_spacing(
                    draw, word, cursor_x, cur_y, font, text_rgba
                )
                cursor_x += ww
                # Add space between words
                if wi < len(words) - 1:
                    space_w, _ = self._measure_text_with_spacing(" ", font)
                    cursor_x += space_w

            cur_y += int(lh * line_spacing_factor)

        return text_layer, word_positions

    # ── glow physics ───────────────────────────────────────────────────

    def _render_glow_layers(self, word_positions: List[dict]) -> Image.Image:
        """Render multi-layer glow for keyword-matched words.

        Returns an RGBA image with all glow layers composited.
        """
        w, h = self.resolution
        glow_rgba = _hex_to_rgba(self.glow_color)
        composite = Image.new("RGBA", (w, h), (0, 0, 0, 0))

        # Find which words should glow (case-insensitive partial match)
        glow_words = []
        for wp in word_positions:
            clean = wp["word"].strip(".,!?;:'\"")
            if any(
                kw.lower() == clean.lower() for kw in self.glow_keywords
            ):
                glow_words.append(wp)

        if not glow_words:
            return composite

        for gl in self.glow_layers:
            layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            layer_draw = ImageDraw.Draw(layer)

            for wp in glow_words:
                self._draw_text_with_spacing(
                    layer_draw,
                    wp["word"],
                    wp["x"],
                    wp["y"],
                    wp["font"],
                    glow_rgba,
                )

            # Gaussian blur this layer
            layer = layer.filter(ImageFilter.GaussianBlur(radius=gl.blur_radius))

            # Scale alpha by opacity
            arr = np.array(layer, dtype=np.float64)
            arr[:, :, 3] *= gl.opacity
            layer = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")

            composite = Image.alpha_composite(composite, layer)

        return composite

    # ── layer builder ──────────────────────────────────────────────────

    def _build_layers(self) -> None:
        """Pre-build the static layers (background, text, glow).

        Called once; subsequent frames reuse these layers and apply motion.
        """
        if self._bg_array is not None:
            return  # already built

        self._bg_array = self._render_background()
        self._text_layer, word_positions = self._render_text_layout()
        self._glow_composite = self._render_glow_layers(word_positions)

    # ── per-frame compositing ──────────────────────────────────────────

    @staticmethod
    def _ease_out_cubic(t: float) -> float:
        return 1.0 - (1.0 - t) ** 3

    def _compose_frame(self, t: float) -> Image.Image:
        """Composite a single frame at time *t* seconds.

        Steps:
        1. Start with cinematic background.
        2. Apply ease-out cubic zoom to glow + text layers.
        3. Composite: bg → glow → text.
        4. Apply fade-in / fade-out opacity.
        """
        w, h = self.resolution
        dur = self.duration

        # --- Background (static, no zoom) ----------------------------------
        bg = Image.fromarray(self._bg_array, "RGB").convert("RGBA")

        # --- Zoom factor ----------------------------------------------------
        progress = self._ease_out_cubic(t / dur) if dur > 0 else 0.0
        scale = 1.0 + self.max_zoom * progress

        # --- Scale glow + text together ------------------------------------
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

        glow_z = _zoom(self._glow_composite)
        text_z = _zoom(self._text_layer)

        # --- Composite layers -----------------------------------------------
        frame = Image.alpha_composite(bg, glow_z)
        frame = Image.alpha_composite(frame, text_z)

        # --- Fade in / out --------------------------------------------------
        opacity = 1.0
        if self.fade_in > 0 and t < self.fade_in:
            opacity = t / self.fade_in
        elif self.fade_out > 0 and t > dur - self.fade_out:
            opacity = (dur - t) / self.fade_out
        opacity = max(0.0, min(1.0, opacity))

        if opacity < 1.0:
            # Blend toward the background base color for fade
            base_fill = Image.new("RGBA", (w, h), _hex_to_rgba(self.bg_color))
            frame_arr = np.array(frame, dtype=np.float64)
            base_arr = np.array(base_fill, dtype=np.float64)
            blended = base_arr + (frame_arr - base_arr) * opacity
            frame = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), "RGBA")

        return frame

    # ── string repr ────────────────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"HookScene(lines={self.lines!r}, "
            f"glow_keywords={self.glow_keywords!r}, "
            f"duration={self.duration}s, "
            f"resolution={self.resolution})"
        )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Render a premium hook scene")
    parser.add_argument(
        "--line1", default="AI Is Not", help="First text line"
    )
    parser.add_argument(
        "--line2", default="Replacing You.", help="Second text line"
    )
    parser.add_argument(
        "--glow", nargs="*", default=["Not", "Replacing"],
        help="Keywords to apply glow to",
    )
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--output", default=None, help="Output MP4 path")
    args = parser.parse_args()

    scene = HookScene(
        lines=[args.line1, args.line2],
        glow_keywords=args.glow,
        duration=args.duration,
    )
    out = scene.render(args.output)
    print(f"✅  Hook scene saved → {out}")
