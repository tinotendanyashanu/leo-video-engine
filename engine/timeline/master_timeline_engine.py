"""
MasterTimelineEngine v1 — Top-level orchestration for Leo Video Engine.

Coordinates multiple scenes, subtitles, and global trimming logic.
This module is pure Python and deterministic, free of MoviePy/rendering.
"""

from typing import Any, Dict, List, Optional

class MasterTimelineEngine:
    """
    Orchestration layer that coordinates scenes, subtitles, and silence trimming.

    Parameters
    ----------
    scenes : list
        Ordered list of scene objects dicts/metadata.
        For orchestration, we just need them to have a `duration` attribute
        or be a dict with a `duration` key. We assume they have a `duration`
        property and optionally an `id` or `name`.
    subtitles : SubtitleScene | None, optional
        Subtitle metadata/engine to align with the global timeline.
    trim_engine : SilenceTrimEngine | None, optional
        Engine that dictates which segments to cut/keep.
    """

    def __init__(
        self,
        scenes: List[Any],
        subtitles: Optional[Any] = None,
        trim_engine: Optional[Any] = None,
    ):
        self._scenes = scenes
        self._subtitles = subtitles
        self._trim_engine = trim_engine

        # Internal state
        self.original_duration = 0.0
        self.trimmed_duration = 0.0
        
        self.scene_map: List[Dict[str, Any]] = []
        self.timeline_segments: List[Dict[str, Any]] = []
        self.render_plan: Dict[str, Any] = {}

    def build_timeline(self) -> None:
        """
        Compute cumulative scene offsets without trimming.
        Populates self.scene_map.
        """
        self.scene_map = []
        current_time = 0.0

        for idx, scene in enumerate(self._scenes):
            # Extract duration (support both objects and dicts)
            duration = getattr(scene, 'duration', None)
            if duration is None and isinstance(scene, dict):
                duration = scene.get('duration', 0.0)

            name = getattr(scene, 'name', f"scene_{idx}")
            if not getattr(scene, 'name', None) and isinstance(scene, dict):
                name = scene.get('name', f"scene_{idx}")

            duration = round(float(duration or 0.0), 3)

            start_time = current_time
            end_time = round(current_time + duration, 3)

            self.scene_map.append({
                "id": str(idx),
                "name": name,
                "start": start_time,
                "end": end_time,
                "duration": duration,
                "trimmed_duration": duration, # Updated in apply_trim_logic
                "trim_adjustments": []
            })
            
            current_time = end_time

        self.original_duration = round(current_time, 3)
        self.trimmed_duration = self.original_duration

        if not self._trim_engine:
            # If no trim engine, scenes are segments
            self.timeline_segments = [
                {
                    "type": "keep",
                    "start": s["start"],
                    "end": s["end"],
                    "duration": s["duration"]
                } for s in self.scene_map
            ]

    def apply_trim_logic(self) -> None:
        """
        Apply cutting logic from the SilenceTrimEngine to the scenes
        and subtitles, if provided.
        """
        if not self._trim_engine:
            return

        # Ensure timeline is built
        if not self.scene_map:
            self.build_timeline()

        # The trim_engine gives us a sequence of keep/cut segments based on global timestamps
        # However, the SilenceTrimEngine works up to the duration of the audio (whisper).
        # We need to map those trims onto our scenes.
        
        self.timeline_segments = []
        global_trimmed_duration = 0.0

        target_trims = getattr(self._trim_engine, "timeline", [])

        # Filter trims that actually fall within our original_duration
        # (in case scenes are shorter than audio, or vice versa)
        
        for trim in target_trims:
            if trim["type"] != "keep":
                continue

            t_start = max(0.0, float(trim["start"]))
            t_end = min(self.original_duration, float(trim["end"]))

            if t_start >= t_end:
                continue

            duration = round(t_end - t_start, 3)
            
            self.timeline_segments.append({
                "type": "keep",
                "start": float(t_start),
                "end": float(t_end),
                "duration": duration
            })

            global_trimmed_duration += duration

        self.trimmed_duration = round(global_trimmed_duration, 3)

        # Apply trimming to individual scenes
        for scene in self.scene_map:
            s_start = scene["start"]
            s_end = scene["end"]
            
            scene_keep_duration = 0.0
            
            for trim in self.timeline_segments:
                if trim["type"] != "keep":
                    continue
                
                # Intersection of trim and scene
                i_start = max(s_start, trim["start"])
                i_end = min(s_end, trim["end"])

                if i_start < i_end:
                    scene_keep_duration += (i_end - i_start)
                    
            scene["trimmed_duration"] = round(scene_keep_duration, 3)

        # Note: Subtitle re-alignment is purely a data structure adjustment for down-stream rendering.
        # It depends on how SubtitleScene consumes data. If SubtitleScene is already initialized with 
        # actual Whisper timestamps, SilenceTrimEngine *already* matches those exact timestamps.
        # We don't necessarily need to rewrite internal SubtitleScene structures unless rendered 
        # relative to start of timeline without a Master timeline rendering engine.
        # But we can provide a map or a flag.

    def generate_render_plan(self) -> Dict[str, Any]:
        """
        Produce a pure-data structure detailing the final rendering plan.
        """
        # Build if not built
        if not self.scene_map:
            self.build_timeline()
            self.apply_trim_logic()

        has_subtitles = self._subtitles is not None
        has_trimming = self._trim_engine is not None

        return {
            "metadata": {
                "original_duration": self.original_duration,
                "trimmed_duration": self.trimmed_duration,
                "has_subtitles": has_subtitles,
                "has_trimming": has_trimming,
                "compression_ratio": self.summary()["compression_ratio"]
            },
            "scenes": self.scene_map,
            "timeline_segments": self.timeline_segments,
            "subtitle_blocks": getattr(self._subtitles, "blocks", []) if self._subtitles else []
        }

    def generate_ffmpeg_master_filter(self) -> str:
        """
        Generate FFmpeg command for the total rendering plan.
        If a SilenceTrimEngine is given, we delegate to its generator.
        (Future: if we transition scenes with crossfades, it goes here).
        """
        if self._trim_engine and hasattr(self._trim_engine, "generate_ffmpeg_filter"):
            return self._trim_engine.generate_ffmpeg_filter()
        return ""

    def summary(self) -> Dict[str, Any]:
        """
        Return a high-level summary of the engine state.
        """
        ratio = 1.0
        if self.original_duration > 0:
            ratio = round(self.trimmed_duration / self.original_duration, 2)

        return {
            "original_duration": self.original_duration,
            "trimmed_duration": self.trimmed_duration,
            "compression_ratio": ratio,
            "num_scenes": len(self._scenes),
            "num_segments": len(self.timeline_segments),
            "has_subtitles": self._subtitles is not None
        }

    def __repr__(self) -> str:
        s = self.summary()
        return (
            f"MasterTimelineEngine(scenes={s['num_scenes']}, "
            f"dur={s['trimmed_duration']}/{s['original_duration']}s, "
            f"ratio={s['compression_ratio']:.2f})"
        )
