"""Run a RenderPlan with FFmpeg. Side effects live here and nowhere else in render/."""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

from commentary.config import RenderConfig, RenderProfile
from commentary.domain.media import MediaManifest
from commentary.errors import RenderError, ToolError
from commentary.logging_setup import get_logger
from commentary.media.tools import run_tool
from commentary.render import ffmpeg as fb
from commentary.render.plan import RenderPlan, VideoSegment

_log = get_logger("RENDER")


@dataclass(frozen=True)
class ExecutionStats:
    segments_encoded: int
    segments_reused: int
    seconds: float


def _segment_key(seg: VideoSegment, manifest: MediaManifest, profile: RenderProfile, render: RenderConfig) -> str:
    blob = json.dumps(
        {
            "kind": seg.kind, "frames": seg.frames, "seek": str(seg.seek),
            "profile": profile.model_dump(mode="json"), "preset": render.preset, "crf": render.crf,
            "threads": render.ffmpeg_threads, "src": manifest.fingerprint,
        },
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:10]


def _run(argv: list[str], what: str) -> None:
    try:
        run_tool(argv)
    except ToolError as exc:
        raise RenderError(f"{what} failed: {exc}") from exc


def execute_plan(
    *,
    plan: RenderPlan,
    source: Path,
    manifest: MediaManifest,
    profile: RenderProfile,
    render: RenderConfig,
    ffmpeg: str,
    work_dir: Path,
    output: Path,
) -> ExecutionStats:
    started = time.monotonic()
    work_dir.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)

    names: list[str] = []
    encoded = reused = 0
    total = len(plan.video)
    for seg in plan.video:
        name = f"v{seg.index:04d}_{seg.kind}_{_segment_key(seg, manifest, profile, render)}.mp4"
        names.append(name)
        target = work_dir / name
        label = f"video segment {seg.index + 1}/{total} ({seg.kind}, {seg.frames} frames)"
        if target.is_file() and target.stat().st_size > 0:
            _log.info("%s: cached", label)
            reused += 1
            continue
        partial = work_dir / name.replace(".mp4", ".partial.mp4")
        builder = fb.source_segment_cmd if seg.kind == "source" else fb.freeze_segment_cmd
        _run(builder(ffmpeg, source=source, seg=seg, out=partial, render=render, profile=profile), label)
        os.replace(partial, target)
        _log.info("%s: encoded", label)
        encoded += 1

    for stale in work_dir.glob("v????_*.mp4"):
        if stale.name not in names:
            stale.unlink()

    list_file = work_dir / "concat.txt"
    list_file.write_text(fb.concat_list_text(names), encoding="utf-8")
    video = work_dir / "video.mp4"
    video_tmp = work_dir / "video.partial.mp4"
    _run(fb.concat_video_cmd(ffmpeg, list_file=list_file, out=video_tmp), "joining video segments")
    os.replace(video_tmp, video)

    audio = work_dir / "audio.wav"
    audio_tmp = work_dir / "audio.partial.wav"
    _log.info("building audio track (%d pieces, %d overlays)", len(plan.audio), len(plan.overlays))
    _run(fb.audio_mix_cmd(ffmpeg, source=source, plan=plan, out=audio_tmp), "building the audio track")
    os.replace(audio_tmp, audio)

    out_tmp = output.with_name(output.stem + ".partial" + output.suffix)
    _run(fb.mux_cmd(ffmpeg, video=video, audio=audio, out=out_tmp, render=render, plan=plan), "muxing the final video")
    os.replace(out_tmp, output)

    return ExecutionStats(encoded, reused, round(time.monotonic() - started, 2))
