"""RenderPlan -> FFmpeg argument lists.

Every function returns ``list[str]`` for ``subprocess`` (never a shell string) and
is pure, so it can be unit-tested without running FFmpeg. Nothing here ever sees
text from the LLM: only validated numbers and paths reach these builders.

Video is rendered as small *segments* (one FFmpeg call each, cached on disk) and
joined with the concat demuxer in stream-copy mode; audio is assembled sample-exactly
in one streaming pass. Both are muxed at the end. This keeps memory flat on long
videos and lets an interrupted render resume where it stopped.
"""
from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

from commentary.config import RenderConfig, RenderProfile
from commentary.render.plan import AudioSegment, RenderPlan, VideoSegment

_BASE = ["-hide_banner", "-nostdin", "-nostats", "-loglevel", "error", "-y"]


def fmt_seconds(value: Fraction) -> str:
    """Seconds as a decimal, floored to the microsecond (never rounds *up* past a frame)."""
    micros = (value.numerator * 1_000_000) // value.denominator
    return f"{micros / 1_000_000:.6f}"


def _rate(fps: Fraction) -> str:
    return f"{fps.numerator}/{fps.denominator}"


def fit_filter(profile: RenderProfile) -> str:
    """Scale/crop/pad the source into the profile's frame. Output is always yuv420p, SAR 1."""
    w, h = profile.width, profile.height
    if profile.fit == "cover":
        core = (
            f"scale={w}:{h}:force_original_aspect_ratio=increase,"
            f"crop={w}:{h}:(iw-ow)*{profile.focal_x:.4f}:(ih-oh)*{profile.focal_y:.4f}"
        )
    else:
        core = f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black"
    return f"{core},setsar=1,format=yuv420p"


def _encode_args(render: RenderConfig, profile: RenderProfile) -> list[str]:
    fps = profile.frame_rate
    timescale = fps.numerator * math.ceil(10000 / fps.numerator)  # integer ticks per frame
    args = [
        "-an", "-c:v", "libx264", "-preset", render.preset, "-crf", str(render.crf),
        "-pix_fmt", "yuv420p", "-r", _rate(fps), "-g", str(max(1, round(float(fps) * 2))),
        "-video_track_timescale", str(timescale),
    ]
    if render.ffmpeg_threads:
        args += ["-threads", str(render.ffmpeg_threads)]
    return args


def source_segment_cmd(ffmpeg: str, *, source: Path, seg: VideoSegment, out: Path, render: RenderConfig, profile: RenderProfile) -> list[str]:
    fps = profile.frame_rate
    vf = f"setpts=PTS-STARTPTS,fps=fps={_rate(fps)},{fit_filter(profile)},tpad=stop_mode=clone:stop=-1"
    cmd = [ffmpeg, *_BASE]
    if seg.seek > 0:
        cmd += ["-ss", fmt_seconds(seg.seek)]
    cmd += ["-i", str(source), "-vf", vf, "-frames:v", str(seg.frames), *_encode_args(render, profile), str(out)]
    return cmd


def freeze_segment_cmd(ffmpeg: str, *, source: Path, seg: VideoSegment, out: Path, render: RenderConfig, profile: RenderProfile) -> list[str]:
    fps = profile.frame_rate
    vf = (
        f"setpts=PTS-STARTPTS,trim=end_frame=1,{fit_filter(profile)},"
        f"loop=loop=-1:size=1:start=0,setpts=N*{fps.denominator}/({fps.numerator}*TB)"
    )
    cmd = [ffmpeg, *_BASE]
    if seg.seek > 0:
        cmd += ["-ss", fmt_seconds(seg.seek)]
    cmd += ["-i", str(source), "-vf", vf, "-frames:v", str(seg.frames), *_encode_args(render, profile), str(out)]
    return cmd


def concat_video_cmd(ffmpeg: str, *, list_file: Path, out: Path) -> list[str]:
    return [ffmpeg, *_BASE, "-f", "concat", "-i", str(list_file), "-c", "copy", str(out)]


def concat_list_text(segment_names: list[str]) -> str:
    for name in segment_names:
        if not name.replace("_", "").replace(".", "").replace("-", "").isalnum():
            raise ValueError(f"unsafe segment file name for concat list: {name!r}")
    return "".join(f"file '{name}'\n" for name in segment_names)


def audio_mix_cmd(ffmpeg: str, *, source: Path, plan: RenderPlan, out: Path) -> list[str]:
    """One streaming pass: exact-length source/silence pieces, then commentary + SFX mixed on top."""
    sr, ch = plan.sample_rate, plan.channels
    layout = "stereo" if ch == 2 else "mono"
    afmt = f"aformat=sample_fmts=fltp:sample_rates={sr}:channel_layouts={layout}"

    inputs: list[str] = []
    n_inputs = 0
    chains: list[str] = []
    labels: list[str] = []

    for seg in plan.audio:
        if seg.samples <= 0:
            continue
        label = f"s{len(labels)}"
        if seg.kind == "source":
            length = Fraction(seg.samples, sr) + Fraction(1, 4)
            inputs += ["-ss", fmt_seconds(seg.seek), "-t", fmt_seconds(length), "-i", str(source)]
            chains.append(f"[{n_inputs}:a:0]{afmt},apad,atrim=end_sample={seg.samples},asetpts=N/SR/TB[{label}]")
            n_inputs += 1
        else:
            chains.append(f"anullsrc=r={sr}:cl={layout},atrim=end_sample={seg.samples},asetpts=N/SR/TB[{label}]")
        labels.append(label)

    joined = "".join(f"[{l}]" for l in labels)
    base_label = "base" if plan.overlays else "aout"
    chains.append(f"{joined}concat=n={len(labels)}:v=0:a=1[{base_label}]")

    if plan.overlays:
        mix_in = ["[base]"]
        for j, ov in enumerate(plan.overlays):
            inputs += ["-i", str(ov.path)]
            delays = "|".join([f"{ov.start_sample}S"] * ch)
            chains.append(f"[{n_inputs}:a:0]{afmt},volume={ov.gain:.4f},adelay={delays}[o{j}]")
            mix_in.append(f"[o{j}]")
            n_inputs += 1
        chains.append(
            f"{''.join(mix_in)}amix=inputs={len(mix_in)}:duration=first:normalize=0,"
            f"alimiter=limit=0.95:level=0[aout]"
        )

    return [
        ffmpeg, *_BASE, *inputs,
        "-filter_complex", ";".join(chains),
        "-map", "[aout]", "-c:a", "pcm_s16le", "-ar", str(sr), "-ac", str(ch), str(out),
    ]


def mux_cmd(ffmpeg: str, *, video: Path, audio: Path, out: Path, render: RenderConfig, plan: RenderPlan) -> list[str]:
    return [
        ffmpeg, *_BASE, "-i", str(video), "-i", str(audio),
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
        "-c:a", "aac", "-b:a", render.audio_bitrate, "-ar", str(plan.sample_rate), "-ac", str(plan.channels),
        "-movflags", "+faststart", str(out),
    ]
