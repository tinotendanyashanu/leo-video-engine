"""
Leo Video Engine — Entry point.

Quick demo: render cinematic hook, concept, and concept-v1 scenes.
"""

import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from engine.scenes.hook import HookScene
from engine.scenes.concept import ConceptScene


def render_hook() -> None:
    scene = HookScene(
        lines=["AI Is Not", "Replacing You."],
        glow_keywords=["Not", "Replacing"],
        duration=5.0,
    )

    output_path = os.path.join(_ROOT, "output", "hook_scene.mp4")
    result = scene.render(output_path)
    print(f"\n🎬 Hook scene rendered → {result}")


def render_concept() -> None:
    scene = ConceptScene(
        text="AI amplifies human potential when guided with intention and clarity",
        glow_keywords=["amplifies", "intention"],
        duration=6.0,
    )

    output_path = os.path.join(_ROOT, "output", "concept_scene.mp4")
    result = scene.render(output_path)

    # Print word-level layout for verification
    print("\n📐 Word Layout:")
    for w in scene.get_word_layout():
        marker = "🟢" if w.highlight else "  "
        print(f"  {marker} L{w.line_index} | '{w.text}' @ ({w.x}, {w.y}) "
              f"{w.width}×{w.height}")

    print(f"\n🎬 Concept scene rendered → {result}")


def render_concept_v1() -> None:
    """Render the timestamp-aware concept scene with word-level pulse."""
    from engine.scenes.concept_scene import ConceptScene as ConceptSceneV1

    timestamps = [
        {"word": "AI", "start": 0.0, "end": 0.4},
        {"word": "doesn't", "start": 0.4, "end": 0.8},
        {"word": "replace", "start": 0.8, "end": 1.2},
        {"word": "developers.", "start": 1.2, "end": 1.8},
    ]

    scene = ConceptSceneV1(
        lines=["AI doesn't replace", "developers."],
        timestamps=timestamps,
    )

    print(f"\n🎬 {scene!r}")
    print("\n📝 Merged words:")
    for w in scene.words:
        print(f"  [{w['id']}] '{w['text']}' "
              f"({w['x']}, {w['y']}) {w['width']}×{w['height']} "
              f"⏱ {w['start']:.2f}–{w['end']:.2f}")

    output_path = os.path.join(_ROOT, "output", "concept_scene_v1.mp4")
    result = scene.render(output_path)
    print(f"\n✅ Concept Scene v1 saved → {result}")


def render_subtitle_v1() -> None:
    """Render the timestamp-aware subtitle overlay."""
    from engine.scenes.subtitle_scene import SubtitleScene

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
    print(f"\n🎬 {scene!r}")

    print("\n📦 Subtitle blocks:")
    for i, block in enumerate(scene.blocks):
        word_texts = " ".join(w["text"] for w in block["words"])
        print(f"  [{i}] {block['start']:.2f}–{block['end']:.2f} "
              f"({block['duration']:.2f}s): {word_texts}")

    output_path = os.path.join(_ROOT, "output", "subtitle_scene_v1.mp4")
    result = scene.render(output_path)
    print(f"\n✅ Subtitle Scene v1 saved → {result}")


def demo_master_timeline() -> None:
    """Demonstrate MasterTimelineEngine orchestration."""
    import json
    from engine.timing.timestamp_core import TimestampCore
    from engine.timing.silence_trim_engine import SilenceTrimEngine
    from engine.timeline.master_timeline_engine import MasterTimelineEngine

    # 1. Mock Scenes
    scenes = [
        {"name": "hook", "duration": 3.0},
        {"name": "concept", "duration": 5.0}
    ]

    # 2. Mock Subtitles
    class MockSubtitles:
        blocks = [{"start": 1.0, "end": 2.5, "text": "AI amplifies human potential"}]

    # 3. Trim Engine (silence from 2.0 to 4.0)
    words = [
        {"word": "AI", "start": 0.0, "end": 2.0, "duration": 2.0},
        {"word": "amplifies", "start": 4.0, "end": 5.0, "duration": 1.0},
    ]
    tc = TimestampCore(words)
    trim_engine = SilenceTrimEngine(tc, silence_threshold=1.5)

    # 4. Master Engine
    engine = MasterTimelineEngine(
        scenes=scenes,
        subtitles=MockSubtitles(),
        trim_engine=trim_engine
    )

    print("\n🎬 MasterTimelineEngine")
    plan = engine.generate_render_plan()
    
    print("\n📊 Generated Render Plan:")
    print(json.dumps(plan, indent=2))
    
    print("\n🎞️ FFmpeg Filter:")
    print(engine.generate_ffmpeg_master_filter())
    
    print(f"\n✅ Orchestration complete: {engine!r}")



if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Leo Video Engine CLI")
    parser.add_argument(
        "scene",
        nargs="?",
        default="concept",
        choices=["hook", "concept", "concept-v1", "subtitle-v1", "master", "all"],
        help="Scene to render (default: concept)",
    )
    args = parser.parse_args()

    if args.scene in ("hook", "all"):
        render_hook()
    if args.scene in ("concept", "all"):
        render_concept()
    if args.scene in ("concept-v1", "all"):
        render_concept_v1()
    if args.scene in ("subtitle-v1", "all"):
        render_subtitle_v1()
    if args.scene in ("master", "all"):
        demo_master_timeline()

