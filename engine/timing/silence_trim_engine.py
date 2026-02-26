"""
SilenceTrimEngine v1 — Intelligent trimming logic for Leo Video Engine.

Converts timestamp silence detection into structured edit decisions and
FFmpeg-compatible trim instructions. Rendering-agnostic pure logic.
"""

from typing import Any, Dict, List

from .timestamp_core import TimestampCore, _PRECISION


class SilenceTrimEngine:
    """Pure-logic engine for silence removal and timeline tightnening.

    Parameters
    ----------
    timestamp_core : TimestampCore
        The core timing data instance.
    silence_threshold : float, default 0.5
        Duration in seconds to be considered a silence gap.
    min_keep_duration : float, default 0.3
        Keep segments shorter than this will be merged into cuts.
    min_cut_duration : float, default 0.5
        Cut segments shorter than this will be merged into keeps.
    merge_threshold : float, default 0.2
        (Not directly used in simple merge rules, but kept for future expansion).
    """

    def __init__(
        self,
        timestamp_core: TimestampCore,
        silence_threshold: float = 0.5,
        min_keep_duration: float = 0.3,
        min_cut_duration: float = 0.5,
        merge_threshold: float = 0.2,
    ):
        self._tc = timestamp_core
        self.silence_threshold = silence_threshold
        self.min_keep_duration = min_keep_duration
        self.min_cut_duration = min_cut_duration
        self.merge_threshold = merge_threshold

        self.silences: List[Dict[str, float]] = []
        self.timeline: List[Dict[str, Any]] = []
        self.trimmed_segments: List[Dict[str, float]] = []

        # If there are no words, the timeline is empty.
        if not self._tc.words:
            return

        self._process()

    def _process(self) -> None:
        """Run the full trim pipeline eagerly."""
        self.silences = self._tc.detect_silences(threshold=self.silence_threshold)
        self._build_initial_timeline()
        self._apply_merge_logic()
        self._extract_trimmed_segments()

    def _build_initial_timeline(self) -> None:
        """Construct the alternating keep/cut timeline."""
        total_duration = self._tc.words[-1]["end"]
        self.timeline = []

        current_time = 0.0

        for silence in self.silences:
            s_start = silence["start"]
            s_end = silence["end"]

            # Keep segment before silence
            if s_start > current_time:
                self.timeline.append({
                    "type": "keep",
                    "start": round(current_time, _PRECISION),
                    "end": round(s_start, _PRECISION),
                    "duration": round(s_start - current_time, _PRECISION)
                })

            # Cut segment for the silence
            self.timeline.append({
                "type": "cut",
                "start": round(s_start, _PRECISION),
                "end": round(s_end, _PRECISION),
                "duration": round(s_end - s_start, _PRECISION)
            })

            current_time = s_end

        # Final keep segment after the last silence
        if current_time < total_duration:
            self.timeline.append({
                "type": "keep",
                "start": round(current_time, _PRECISION),
                "end": round(total_duration, _PRECISION),
                "duration": round(total_duration - current_time, _PRECISION)
            })

    def _apply_merge_logic(self) -> None:
        """Merge short segments and consolidate adjacent blocks of same type."""

        # Pass 1: Tag short segments with inverted target type
        for i, seg in enumerate(self.timeline):
            if seg["type"] == "keep" and seg["duration"] < self.min_keep_duration:
                # Can only flip to cut if it's not the only segment
                if len(self.timeline) > 1:
                    seg["type"] = "cut"
            elif seg["type"] == "cut" and seg["duration"] < self.min_cut_duration:
                seg["type"] = "keep"

        # Pass 2: Consolidate adjacent same-type segments
        merged = []
        for seg in self.timeline:
            if not merged:
                merged.append(seg)
                continue

            last = merged[-1]
            if last["type"] == seg["type"]:
                # Extend the last segment
                last["end"] = seg["end"]
                last["duration"] = round(last["end"] - last["start"], _PRECISION)
            else:
                merged.append(seg)

        # Pass 3: Remove zero-duration segments
        self.timeline = [s for s in merged if s["duration"] > 0]

    def _extract_trimmed_segments(self) -> None:
        """Extract only the 'keep' segments."""
        self.trimmed_segments = [
            {"start": s["start"], "end": s["end"]}
            for s in self.timeline
            if s["type"] == "keep"
        ]

    def generate_ffmpeg_filter(self) -> str:
        """Generate FFmpeg filter_complex concat command."""
        if not self.trimmed_segments:
            return ""

        lines = []
        n_segments = len(self.trimmed_segments)

        for i, seg in enumerate(self.trimmed_segments):
            start = seg["start"]
            end = seg["end"]
            lines.append(f"[0:v]trim=start={start}:end={end},setpts=PTS-STARTPTS[v{i}];")
            lines.append(f"[0:a]atrim=start={start}:end={end},asetpts=PTS-STARTPTS[a{i}];")

        # Layout concat maps
        maps = "".join([f"[v{i}][a{i}]" for i in range(n_segments)])
        lines.append(f"{maps}concat=n={n_segments}:v=1:a=1[outv][outa]")

        filter_str = "\n".join(lines)
        return filter_str

    def summary(self) -> Dict[str, Any]:
        """Compute trimming stats."""
        if not self._tc.words:
            return {
                "original_duration": 0.0,
                "trimmed_duration": 0.0,
                "cut_duration": 0.0,
                "num_cuts": 0,
                "compression_ratio": 1.0,
            }

        original_duration = self._tc.words[-1]["end"]

        # Calculate durations from the cleaned timeline
        cut_duration = sum(s["duration"] for s in self.timeline if s["type"] == "cut")
        cut_duration = round(cut_duration, _PRECISION)
        
        trimmed_duration = round(original_duration - cut_duration, _PRECISION)

        num_cuts = sum(1 for s in self.timeline if s["type"] == "cut")

        compression_ratio = 1.0
        if original_duration > 0:
            compression_ratio = round(trimmed_duration / original_duration, 2)

        return {
            "original_duration": original_duration,
            "trimmed_duration": trimmed_duration,
            "cut_duration": cut_duration,
            "num_cuts": num_cuts,
            "compression_ratio": compression_ratio,
        }

    def __repr__(self) -> str:
        s = self.summary()
        return (
            f"SilenceTrimEngine(cuts={s['num_cuts']}, "
            f"ratio={s['compression_ratio']:.2f}, "
            f"len={s['trimmed_duration']}s)"
        )
