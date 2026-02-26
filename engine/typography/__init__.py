"""
Typography Infrastructure — Word-level rendering engine for the Leo Video Engine.

Provides reusable layout, glow, and background systems for all scene types.
"""

from engine.typography.layout import WordInfo, LayoutConfig, WordLayout
from engine.typography.glow import GlowLayer, GlowConfig, render_word_glow, CONCEPT_GLOW_PRESET, HOOK_GLOW_PRESET
from engine.typography.background import BackgroundConfig, render_cinematic_background, CONCEPT_BG_PRESET, HOOK_BG_PRESET

__all__ = [
    "WordInfo",
    "LayoutConfig",
    "WordLayout",
    "GlowLayer",
    "GlowConfig",
    "render_word_glow",
    "CONCEPT_GLOW_PRESET",
    "HOOK_GLOW_PRESET",
    "BackgroundConfig",
    "render_cinematic_background",
    "CONCEPT_BG_PRESET",
    "HOOK_BG_PRESET",
]
