"""
Cinematic Background Engine — Reusable programmatic backgrounds for the Leo Video Engine.

Generates charcoal-based backgrounds with radial gradient, subtle vignette,
and micro film grain. Configurable presets for different scene types ensure
visual consistency without any external image assets.

Usage:
    from engine.typography.background import render_cinematic_background, CONCEPT_BG_PRESET

    bg_array = render_cinematic_background(CONCEPT_BG_PRESET, resolution=(1920, 1080))
    # → np.ndarray (H, W, 3) uint8
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Tuple

import numpy as np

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

def _hex_to_rgb(h: str) -> Tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class BackgroundConfig:
    """Configuration for cinematic background rendering.

    Attributes
    ----------
    base_color : str
        Hex color for the base fill (charcoal dark).
    gradient_boost : float
        How much the center brightens (0.0–0.15). Higher = more visible
        radial light. Hook ~0.08, concept ~0.06.
    gradient_power : float
        Falloff exponent for the radial gradient. Higher = tighter center.
    vignette_strength : float
        Darkening intensity at the corners (0.0–0.5). Hook ~0.35,
        concept ~0.25.
    vignette_power : float
        Falloff exponent for vignette. Higher = sharper edges.
    grain_intensity : float
        Film grain noise amplitude (0.0–0.10). Subtle = 0.03.
    grain_seed : int
        RNG seed for deterministic grain (same seed = identical noise).
    """
    base_color: str = field(default_factory=lambda: BRAND["background"])
    gradient_boost: float = 0.06
    gradient_power: float = 1.6
    vignette_strength: float = 0.25
    vignette_power: float = 2.2
    grain_intensity: float = 0.03
    grain_seed: int = 42


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------

CONCEPT_BG_PRESET = BackgroundConfig(
    base_color=BRAND["background"],
    gradient_boost=0.06,      # subtle center light
    gradient_power=1.6,
    vignette_strength=0.25,   # softer than hook — deep but calm
    vignette_power=2.2,
    grain_intensity=0.03,
    grain_seed=42,
)

HOOK_BG_PRESET = BackgroundConfig(
    base_color=BRAND["background"],
    gradient_boost=0.08,      # more dramatic center
    gradient_power=1.6,
    vignette_strength=0.35,   # stronger edge darkening
    vignette_power=2.2,
    grain_intensity=0.03,
    grain_seed=42,
)


# ---------------------------------------------------------------------------
# Core renderer
# ---------------------------------------------------------------------------

def render_cinematic_background(
    config: BackgroundConfig,
    resolution: Tuple[int, int] = (1920, 1080),
) -> np.ndarray:
    """Generate a cinematic background image.

    Pipeline:
    1. Flat base fill from ``base_color``.
    2. Radial gradient — center receives a subtle brightness boost.
    3. Vignette — corners darken smoothly.
    4. Film grain — monochromatic additive noise for texture.

    Parameters
    ----------
    config : BackgroundConfig
        Visual tuning parameters.
    resolution : tuple[int, int]
        Canvas size (width, height).

    Returns
    -------
    np.ndarray
        (H, W, 3) uint8 array — ready for PIL ``Image.fromarray(arr, 'RGB')``.
    """
    w, h = resolution
    base_rgb = np.array(_hex_to_rgb(config.base_color), dtype=np.float64)

    # ── Radial gradient (center brightened) ─────────────────────────────
    cy, cx = h / 2, w / 2
    Y, X = np.ogrid[0:h, 0:w]
    dist = np.sqrt(
        ((X - cx) / (w * 0.55)) ** 2 + ((Y - cy) / (h * 0.55)) ** 2
    )
    dist = np.clip(dist, 0.0, 1.0)

    gradient_factor = 1.0 + config.gradient_boost * (
        1.0 - dist ** config.gradient_power
    )
    bg = base_rgb[None, None, :] * gradient_factor[:, :, None]

    # ── Vignette (darken edges / corners) ───────────────────────────────
    vig_dist = np.sqrt(
        ((X - cx) / (w * 0.48)) ** 2 + ((Y - cy) / (h * 0.48)) ** 2
    )
    vig_dist = np.clip(vig_dist, 0.0, 1.5)
    vignette = 1.0 - config.vignette_strength * (vig_dist ** config.vignette_power)
    vignette = np.clip(vignette, 0.0, 1.0)
    bg *= vignette[:, :, None]

    # ── Film grain (additive monochromatic noise) ──────────────────────
    rng = np.random.default_rng(config.grain_seed)
    noise = rng.standard_normal((h, w)) * (255 * config.grain_intensity)
    bg += noise[:, :, None]

    return np.clip(bg, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from PIL import Image

    bg = render_cinematic_background(CONCEPT_BG_PRESET)
    img = Image.fromarray(bg, "RGB")

    out = os.path.join(_PROJECT_ROOT, "output", "concept_bg_test.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    img.save(out, "PNG")
    print(f"✅  Concept background test saved → {out}")
