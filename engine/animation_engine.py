"""
Animation Engine — Cinematic motion effects for PNG overlays.

Turns static rendered images (from `glow_engine`) into polished video
clips with slow zoom, fade transitions, and optional pan/drift. Built
for MoviePy 2.x (immutable clip API).

Usage:
    from engine.animation_engine import animate_text_image, build_scene

    clip = animate_text_image("output/glow_test.png", duration=5)
    clip.write_videofile("scene.mp4", fps=30)
"""

from __future__ import annotations

import os
import sys
from typing import Callable, Literal, Tuple

import numpy as np
from moviepy import (
    ColorClip,
    CompositeVideoClip,
    ImageClip,
    vfx,
)

# ---------------------------------------------------------------------------
# Project-root bootstrap
# ---------------------------------------------------------------------------
_ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_ENGINE_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from config import BRAND

# ---------------------------------------------------------------------------
# Helpers — hex → RGB tuple for ColorClip
# ---------------------------------------------------------------------------

def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


# ---------------------------------------------------------------------------
# Zoom / easing functions
# ---------------------------------------------------------------------------

def ease_in_out(t: float) -> float:
    """Smooth ease-in-out curve (cubic)."""
    return 3 * t**2 - 2 * t**3


def ease_out(t: float) -> float:
    """Ease-out curve — fast start, gentle stop."""
    return 1 - (1 - t) ** 3


def linear(t: float) -> float:
    return t


_EASING = {
    "linear": linear,
    "ease_in_out": ease_in_out,
    "ease_out": ease_out,
}


def _make_zoom_fn(
    duration: float,
    start_scale: float,
    end_scale: float,
    easing: str = "ease_in_out",
) -> Callable[[float], float]:
    """Return a ``t -> scale`` function for Resize."""
    ease = _EASING.get(easing, ease_in_out)

    def zoom(t: float) -> float:
        progress = ease(t / duration)
        return start_scale + (end_scale - start_scale) * progress

    return zoom


# ---------------------------------------------------------------------------
# Core animator
# ---------------------------------------------------------------------------

def animate_text_image(
    image_path: str,
    duration: float = 5.0,
    fps: int = 30,
    resolution: Tuple[int, int] = (1920, 1080),
    # Zoom
    zoom_start: float = 1.0,
    zoom_end: float = 1.04,
    easing: str = "ease_in_out",
    # Fade
    fade_in: float = 0.5,
    fade_out: float = 0.5,
    # Pan / drift (pixels per second)
    drift_x: float = 0.0,
    drift_y: float = 0.0,
    # Background
    bg_color: str | Tuple[int, int, int] | None = None,
) -> CompositeVideoClip:
    """Animate a static PNG into a cinematic video clip.

    Parameters
    ----------
    image_path : str
        Path to the rendered PNG (ideally RGBA from ``glow_engine``).
    duration : float
        Clip length in seconds.
    fps : int
        Frames per second for the final comp.
    resolution : tuple[int, int]
        Output canvas (width, height).
    zoom_start / zoom_end : float
        Scale range — e.g. ``(1.0, 1.04)`` gives a gentle push-in.
        Swap them for a pull-out effect.
    easing : str
        ``"linear"``, ``"ease_in_out"``, or ``"ease_out"``.
    fade_in / fade_out : float
        Fade duration in seconds. Set to ``0`` to disable.
    drift_x / drift_y : float
        Horizontal / vertical drift in pixels per second.
        Positive = right / down. Creates a subtle Ken-Burns pan.
    bg_color : str | tuple | None
        Background fill (hex or RGB). Defaults to ``BRAND["background"]``.

    Returns
    -------
    CompositeVideoClip
        Ready to ``.write_videofile()`` or compose into a larger timeline.
    """
    # --- Resolve background color ------------------------------------------
    if isinstance(bg_color, str):
        bg_rgb = _hex_to_rgb(bg_color)
    elif bg_color is None:
        bg_rgb = _hex_to_rgb(BRAND["background"])
    else:
        bg_rgb = bg_color

    w, h = resolution

    # --- Background clip ---------------------------------------------------
    bg = ColorClip(size=(w, h), color=bg_rgb).with_duration(duration).with_fps(fps)

    # --- Image clip --------------------------------------------------------
    img_clip = ImageClip(image_path).with_duration(duration)

    # Apply dynamic zoom via Resize effect with a callable
    zoom_fn = _make_zoom_fn(duration, zoom_start, zoom_end, easing)
    img_clip = img_clip.with_effects([vfx.Resize(zoom_fn)])

    # Fade effects
    effects = []
    if fade_in > 0:
        effects.append(vfx.CrossFadeIn(fade_in))
    if fade_out > 0:
        effects.append(vfx.CrossFadeOut(fade_out))
    if effects:
        img_clip = img_clip.with_effects(effects)

    # Position — centered with optional drift
    if drift_x or drift_y:
        def _drifted_position(t):
            cx = (w - img_clip.w) / 2 + drift_x * t
            cy = (h - img_clip.h) / 2 + drift_y * t
            return (cx, cy)
        img_clip = img_clip.with_position(_drifted_position)
    else:
        img_clip = img_clip.with_position("center")

    # --- Composite ---------------------------------------------------------
    final = CompositeVideoClip([bg, img_clip], size=(w, h)).with_duration(duration)
    return final


# ---------------------------------------------------------------------------
# Preset builders
# ---------------------------------------------------------------------------

def build_scene(
    image_path: str,
    preset: Literal["intro", "hold", "outro", "dramatic"] = "hold",
    duration: float = 5.0,
    **kwargs,
) -> CompositeVideoClip:
    """Quick-build a clip from a named preset.

    Presets
    -------
    ``"intro"``   — zoom-in + long fade-in, perfect for openers.
    ``"hold"``    — subtle zoom, short fades, standard mid-video shot.
    ``"outro"``   — zoom-out + long fade-out, clean endings.
    ``"dramatic"``— slow push-in with extended duration and deep fades.
    """
    presets = {
        "intro": dict(
            zoom_start=0.96,
            zoom_end=1.0,
            fade_in=1.0,
            fade_out=0.3,
            easing="ease_out",
        ),
        "hold": dict(
            zoom_start=1.0,
            zoom_end=1.03,
            fade_in=0.4,
            fade_out=0.4,
            easing="ease_in_out",
        ),
        "outro": dict(
            zoom_start=1.0,
            zoom_end=0.97,
            fade_in=0.3,
            fade_out=1.2,
            easing="ease_in_out",
        ),
        "dramatic": dict(
            zoom_start=1.0,
            zoom_end=1.06,
            fade_in=1.5,
            fade_out=1.5,
            easing="ease_in_out",
            drift_y=-3.0,  # slow upward drift
        ),
    }

    settings = presets.get(preset, presets["hold"])
    settings["duration"] = duration
    settings.update(kwargs)  # caller overrides win
    return animate_text_image(image_path, **settings)


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    test_img = os.path.join(_PROJECT_ROOT, "output", "glow_test.png")

    if not os.path.isfile(test_img):
        print("⚠️  Run glow_engine.py first to generate the test image.")
        sys.exit(1)

    out_dir = os.path.join(_PROJECT_ROOT, "output")
    os.makedirs(out_dir, exist_ok=True)

    out_path = os.path.join(out_dir, "animation_test.mp4")
    clip = build_scene(test_img, preset="dramatic", duration=4.0)
    clip.write_videofile(out_path, fps=30, codec="libx264", logger="bar")
    print(f"✅  Animation render saved → {out_path}")
