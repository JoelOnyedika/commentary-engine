"""Check a rendered file against what the plan promised."""
from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from commentary.config import RenderProfile
from commentary.errors import ToolError
from commentary.media.tools import run_tool
from commentary.render.plan import RenderPlan

DURATION_TOLERANCE_S = 0.15  # AAC priming + container rounding


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str


def validate_output(path: Path, *, plan: RenderPlan, profile: RenderProfile, ffprobe: str) -> list[Check]:
    if not path.is_file() or path.stat().st_size == 0:
        return [Check("output exists", False, f"{path} is missing or empty")]
    checks = [Check("output exists", True, f"{path.stat().st_size} bytes")]
    try:
        proc = run_tool([ffprobe, "-v", "error", "-count_packets", "-print_format", "json",
                         "-show_format", "-show_streams", "-i", str(path)], timeout=120)
        data = json.loads(proc.stdout)
    except (ToolError, json.JSONDecodeError) as exc:
        return checks + [Check("output readable", False, str(exc))]
    checks.append(Check("output readable", True, "ffprobe parsed it"))

    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    if video is None:
        checks.append(Check("video stream", False, "no video stream"))
    else:
        w, h = video.get("width"), video.get("height")
        checks.append(Check("dimensions", (w, h) == (profile.width, profile.height), f"{w}x{h}, expected {profile.width}x{profile.height}"))
        try:
            rate = Fraction(video.get("avg_frame_rate", "0/1"))
        except (ValueError, ZeroDivisionError):
            rate = Fraction(0)
        checks.append(Check("frame rate", rate == profile.frame_rate, f"{rate}, expected {profile.frame_rate}"))
        try:
            frames = int(video.get("nb_read_packets", -1))
        except (TypeError, ValueError):
            frames = -1
        checks.append(Check("frame count", frames == plan.total_frames, f"{frames} frames, expected {plan.total_frames}"))

    if audio is None:
        checks.append(Check("audio stream", False, "no audio stream"))
    else:
        ok = int(audio.get("sample_rate", 0)) == plan.sample_rate and int(audio.get("channels", 0)) == plan.channels
        checks.append(Check("audio format", ok, f"{audio.get('sample_rate')} Hz / {audio.get('channels')} ch, "
                                                f"expected {plan.sample_rate} Hz / {plan.channels} ch"))

    try:
        duration = float(data["format"]["duration"])
    except (KeyError, TypeError, ValueError):
        duration = -1.0
    checks.append(Check("duration", abs(duration - plan.duration) <= DURATION_TOLERANCE_S,
                        f"{duration:.3f}s, expected {plan.duration:.3f}s (+/-{DURATION_TOLERANCE_S}s)"))
    return checks
