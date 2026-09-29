"""Timeline -> render plan. Pure functions: no FFmpeg, no disk writes.

This is where "frame boundaries, audio timing, commentary duration, resume
timing" are decided, with exact integer arithmetic so nothing drifts:

* every cut is an integer *output frame* number;
* audio boundaries are derived from cumulative frame positions, so audio and
  video lengths match to the sample no matter how many pauses there are;
* the plan is expressed in ``Fraction`` seconds, never floats.

Pause semantics: a pause at source time ``t`` (frame ``k = round(t * fps)``)
lets frames ``< k`` play, then freezes on frame ``k-1`` (the last frame the
viewer actually saw), then resumes at frame ``k``. No frame is skipped or repeated.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Literal, Mapping

from commentary.config import RenderConfig, RenderProfile, SoundEffectsConfig
from commentary.domain.media import MediaManifest
from commentary.domain.timeline import Commentary, SoundEffect, SoundIntent, Timeline
from commentary.errors import TimelineError
from commentary.paths import resolve_inside

# Commentary length declared in the timeline must match the real file within this.
DURATION_TOLERANCE_S = 0.05


@dataclass(frozen=True)
class VideoSegment:
    index: int
    kind: Literal["source", "freeze"]
    frames: int
    seek: Fraction          # where to seek in the source file (already half-frame safe)
    out_start_frame: int


@dataclass(frozen=True)
class AudioSegment:
    index: int
    kind: Literal["source", "silence"]
    samples: int
    seek: Fraction          # seconds into the source (only used for kind == "source")


@dataclass(frozen=True)
class Overlay:
    kind: Literal["commentary", "sfx"]
    label: str
    path: Path
    start_sample: int
    gain: float
    duration: float


@dataclass(frozen=True)
class RenderPlan:
    fps: Fraction
    sample_rate: int
    channels: int
    width: int
    height: int
    video: tuple[VideoSegment, ...]
    audio: tuple[AudioSegment, ...]
    overlays: tuple[Overlay, ...]
    total_frames: int
    total_samples: int
    notes: tuple[str, ...] = ()

    @property
    def duration(self) -> float:
        return float(Fraction(self.total_frames) / self.fps)

    def summary(self) -> dict:
        return {
            "fps": f"{self.fps.numerator}/{self.fps.denominator}",
            "size": [self.width, self.height],
            "total_frames": self.total_frames,
            "total_samples": self.total_samples,
            "duration_s": round(self.duration, 6),
            "video_segments": [
                {"index": s.index, "kind": s.kind, "frames": s.frames, "out_start_frame": s.out_start_frame, "seek_s": float(s.seek)}
                for s in self.video
            ],
            "overlays": [
                {"kind": o.kind, "label": o.label, "start_sample": o.start_sample, "gain": o.gain, "duration_s": round(o.duration, 6)}
                for o in self.overlays
            ],
            "notes": list(self.notes),
        }


def _round_half_up(x: Fraction) -> int:
    return int((x + Fraction(1, 2)) // 1)


def required_audio_files(
    timeline: Timeline, *, project_root: Path, sfx_enabled: bool, sfx_paths: Mapping[SoundIntent, Path]
) -> list[Path]:
    """Every audio file the timeline needs measured before planning."""
    files: list[Path] = []
    for ev in timeline.events:
        if isinstance(ev, Commentary):
            try:
                files.append(resolve_inside(project_root, ev.audio))
            except ValueError as exc:
                raise TimelineError(f"COMMENTARY at {ev.at}s: {exc}") from exc
        elif isinstance(ev, SoundEffect) and sfx_enabled:
            path = sfx_paths.get(ev.intent)
            if path is None:
                raise TimelineError(
                    f"SOUND_EFFECT at {ev.at}s uses intent {ev.intent.value!r} but no asset is configured "
                    f"(add it under sound_effects.assets in the config, or set sound_effects.enabled: false)"
                )
            files.append(path)
    return list(dict.fromkeys(files))


def build_plan(
    *,
    timeline: Timeline,
    manifest: MediaManifest,
    profile: RenderProfile,
    render: RenderConfig,
    sfx: SoundEffectsConfig,
    project_root: Path,
    sfx_paths: Mapping[SoundIntent, Path],
    audio_durations: Mapping[Path, float],
) -> RenderPlan:
    fps = profile.frame_rate
    sr = render.audio_sample_rate

    def to_frames(seconds: float) -> int:
        return _round_half_up(Fraction(seconds).limit_denominator(1_000_000) * fps)

    def sample_at(frame: int) -> int:
        return _round_half_up(Fraction(frame) * sr / fps)

    src_frames = to_frames(manifest.duration)
    if src_frames < 1:
        raise TimelineError("source video is shorter than one output frame")

    cuts: list[tuple[int, int]] = []  # (source frame k, pause frames)
    pauses = timeline.pauses
    for p in pauses:
        k = to_frames(p.at)
        pf = to_frames(p.duration)
        if k > src_frames:
            raise TimelineError(f"PAUSE_SOURCE at {p.at}s is past the end of the source ({manifest.duration:.3f}s)")
        if pf < 1:
            raise TimelineError(f"PAUSE_SOURCE at {p.at}s lasts {p.duration}s, shorter than one frame at {float(fps):g} fps")
        if cuts and k == cuts[-1][0]:
            raise TimelineError(f"two pauses land on the same frame (source time {p.at}s at {float(fps):g} fps)")
        cuts.append((k, pf))

    video: list[VideoSegment] = []
    audio: list[AudioSegment] = []
    pause_out_start: list[int] = []
    out = 0
    prev = 0
    has_audio = manifest.has_audio

    def half_frame_seek(frame_index: int) -> Fraction:
        # Seek to the midpoint *before* the wanted frame so rounding can never pick a neighbour.
        return Fraction(0) if frame_index <= 0 else (Fraction(frame_index) - Fraction(1, 2)) / fps

    def add_source(a: int, b: int) -> None:
        nonlocal out
        n = b - a
        if n <= 0:
            return
        video.append(VideoSegment(len(video), "source", n, half_frame_seek(a), out))
        audio.append(AudioSegment(len(audio), "source" if has_audio else "silence", sample_at(out + n) - sample_at(out), Fraction(a) / fps))
        out += n

    def add_freeze(k: int, pf: int) -> None:
        nonlocal out
        idx = min(max(k - 1, 0), src_frames - 1)
        video.append(VideoSegment(len(video), "freeze", pf, half_frame_seek(idx), out))
        audio.append(AudioSegment(len(audio), "silence", sample_at(out + pf) - sample_at(out), Fraction(0)))
        pause_out_start.append(out)
        out += pf

    for k, pf in cuts:
        add_source(prev, k)
        add_freeze(k, pf)
        prev = k
    add_source(prev, src_frames)

    total_frames = out
    total_samples = sample_at(total_frames)
    assert sum(s.samples for s in audio) == total_samples, "audio segments must add up to the output length"
    assert sum(s.frames for s in video) == total_frames

    overlays: list[Overlay] = []
    notes: list[str] = []
    for i, p in enumerate(pauses):
        base = sample_at(pause_out_start[i])
        pause_len = Fraction(cuts[i][1]) / fps
        for c in timeline.commentary_for(p):
            path = resolve_inside(project_root, c.audio)
            actual = audio_durations[path]
            if abs(actual - c.duration) > DURATION_TOLERANCE_S:
                raise TimelineError(
                    f"COMMENTARY at {c.at}s: {c.audio} is {actual:.3f}s long but the timeline says {c.duration:.3f}s. "
                    "The audio changed after the timeline was written; rebuild the timeline from the measured duration."
                )
            needed = Fraction(c.offset).limit_denominator(1_000_000) + Fraction(actual).limit_denominator(1_000_000)
            if needed > pause_len + 1 / fps:
                raise TimelineError(
                    f"COMMENTARY at {c.at}s needs {float(needed):.3f}s but the pause is {float(pause_len):.3f}s "
                    f"({cuts[i][1]} frames at {float(fps):g} fps)"
                )
            overlays.append(Overlay("commentary", c.audio, path, base + round(c.offset * sr), 1.0, actual))
        for e in timeline.sound_effects_for(p):
            if not sfx.enabled:
                notes.append(f"sound effect {e.intent.value!r} at {e.at}s skipped (sound_effects.enabled is false)")
                continue
            path = sfx_paths[e.intent]
            overlays.append(Overlay("sfx", e.intent.value, path, base + round(e.offset * sr), sfx.volume, audio_durations[path]))

    return RenderPlan(
        fps=fps, sample_rate=sr, channels=render.audio_channels,
        width=profile.width, height=profile.height,
        video=tuple(video), audio=tuple(audio), overlays=tuple(overlays),
        total_frames=total_frames, total_samples=total_samples, notes=tuple(notes),
    )
