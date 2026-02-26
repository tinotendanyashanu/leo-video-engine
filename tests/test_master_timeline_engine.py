"""
Tests for MasterTimelineEngine.

Ensures it can orchestrate scenes and coordinate trimming logic
without any dependencies on MoviePy or rendering systems.
"""

import pytest
from typing import Any, Dict, List

from engine.timing.timestamp_core import TimestampCore
from engine.timing.silence_trim_engine import SilenceTrimEngine
from engine.timeline.master_timeline_engine import MasterTimelineEngine

class MockScene:
    def __init__(self, name: str, duration: float):
        self.name = name
        self.duration = duration

class MockSubtitleScene:
    def __init__(self):
        self.blocks = [{"id": 1, "text": "Hello"}]

def test_build_timeline_without_trim_engine():
    scenes = [
        MockScene("scene_0", 5.0),
        MockScene("scene_1", 2.5),
        MockScene("scene_2", 10.0),
    ]

    engine = MasterTimelineEngine(scenes=scenes)
    engine.build_timeline()
    
    # Original duration = 5.0 + 2.5 + 10.0 = 17.5
    assert engine.original_duration == 17.5
    assert engine.trimmed_duration == 17.5
    
    assert len(engine.scene_map) == 3
    assert engine.scene_map[0]["start"] == 0.0
    assert engine.scene_map[0]["end"] == 5.0
    assert engine.scene_map[1]["start"] == 5.0
    assert engine.scene_map[1]["end"] == 7.5
    assert engine.scene_map[2]["start"] == 7.5
    assert engine.scene_map[2]["end"] == 17.5

def test_build_timeline_with_dict_scenes():
    scenes = [
        {"name": "dict_scene_1", "duration": 4.0},
        {"duration": 6.0} # Missing name
    ]

    engine = MasterTimelineEngine(scenes=scenes)
    engine.build_timeline()
    
    assert engine.original_duration == 10.0
    assert engine.scene_map[0]["name"] == "dict_scene_1"
    assert engine.scene_map[1]["name"] == "scene_1" # Auto-generated fallback name

def test_build_timeline_with_trim_engine():
    # Simulate a whisper output with silences
    words = [
        {"word": "Hello", "start": 0.0, "end": 1.0, "duration": 1.0},
        {"word": "world", "start": 3.0, "end": 4.0, "duration": 1.0}, # 2.0s silence 1.0 -> 3.0
    ]
    tc = TimestampCore(words)
    trim_engine = SilenceTrimEngine(tc, silence_threshold=1.0)
    
    scenes = [
        MockScene("hook", 4.0),
    ]

    engine = MasterTimelineEngine(scenes=scenes, trim_engine=trim_engine)
    engine.build_timeline()
    engine.apply_trim_logic()
    
    assert engine.original_duration == 4.0
    # Original: 4.0s. Silence from 1.0 to 3.0 (duration 2.0s). Trimmed should be 2.0s.
    assert engine.trimmed_duration == 2.0
    assert engine.scene_map[0]["trimmed_duration"] == 2.0
    
    summary = engine.summary()
    assert summary["compression_ratio"] == 0.5
    assert summary["num_segments"] == 2 # 0.0-1.0 (keep), 3.0-4.0 (keep)

def test_generate_render_plan():
    scenes = [MockScene("s1", 2.0)]
    subtitles = MockSubtitleScene()
    
    engine = MasterTimelineEngine(scenes=scenes, subtitles=subtitles)
    plan = engine.generate_render_plan()
    
    assert plan["metadata"]["has_subtitles"] is True
    assert plan["metadata"]["has_trimming"] is False
    assert len(plan["scenes"]) == 1
    assert len(plan["subtitle_blocks"]) == 1
    assert plan["subtitle_blocks"][0]["text"] == "Hello"

def test_generate_ffmpeg_master_filter():
    words = [
        {"word": "Cut", "start": 0.0, "end": 1.0, "duration": 1.0},
        {"word": "test", "start": 4.0, "end": 5.0, "duration": 1.0},
    ]
    tc = TimestampCore(words)
    trim_engine = SilenceTrimEngine(tc, silence_threshold=0.5)
    scenes = [MockScene("full_video", 5.0)]
    
    engine = MasterTimelineEngine(scenes=scenes, trim_engine=trim_engine)
    filter_cmd = engine.generate_ffmpeg_master_filter()
    
    assert "[0:v]trim=start=0.0:end=1.0" in filter_cmd
    assert "[0:v]trim=start=4.0:end=5.0" in filter_cmd
