"""FFprobe -> MediaManifest."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

from commentary.domain.media import AudioInfo, MediaManifest, VideoInfo
from commentary.errors import MediaError, ToolError
from commentary.media.tools import run_tool

_HEAD_TAIL = 1024 * 1024


def fingerprint_file(path: Path) -> str:
    """Cheap identity for big files: size + mtime + hash of first and last MiB.

    Good enough to notice "this is a different / changed file" without reading
    gigabytes. It is a cache key, not a security hash.
    """
    st = path.stat()
    h = hashlib.sha256()
    h.update(f"{st.st_size}:{st.st_mtime_ns}".encode())
    with path.open("rb") as fh:
        h.update(fh.read(_HEAD_TAIL))
        if st.st_size > 2 * _HEAD_TAIL:
            fh.seek(-_HEAD_TAIL, 2)
            h.update(fh.read(_HEAD_TAIL))
    return h.hexdigest()[:32]


def _run_ffprobe(path: Path, ffprobe: str) -> dict:
    argv = [ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", "-i", str(path)]
    try:
        proc = run_tool(argv, timeout=120)
    except ToolError as exc:
        raise MediaError(f"cannot read media file {path}: {exc}") from exc
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise MediaError(f"ffprobe returned unreadable output for {path}") from exc


def _parse_rate(*candidates: str | None) -> Fraction | None:
    for c in candidates:
        if not c or c in ("0/0", "0"):
            continue
        try:
            fr = Fraction(c)
        except (ValueError, ZeroDivisionError):
            continue
        if fr > 0:
            return fr
    return None


def manifest_from_ffprobe(data: dict, *, path: Path, fingerprint: str, size_bytes: int) -> MediaManifest:
    """Pure parsing step (unit-testable without ffprobe)."""
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    videos = [s for s in streams if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")]
    if not videos:
        raise MediaError(f"{path} has no video stream")
    v = videos[0]
    rate = _parse_rate(v.get("avg_frame_rate"), v.get("r_frame_rate"))
    if rate is None:
        raise MediaError(f"{path}: cannot determine the video frame rate")

    duration = None
    for raw in (fmt.get("duration"), v.get("duration")):
        try:
            if raw is not None and float(raw) > 0:
                duration = float(raw)
                break
        except (TypeError, ValueError):
            continue
    if duration is None:
        raise MediaError(f"{path}: cannot determine the duration (or it is 0)")

    nb_frames = None
    try:
        if v.get("nb_frames") not in (None, "N/A"):
            nb_frames = int(v["nb_frames"])
    except (TypeError, ValueError):
        nb_frames = None

    audio = []
    for s in streams:
        if s.get("codec_type") == "audio":
            try:
                audio.append(AudioInfo(codec=s.get("codec_name", "unknown"), sample_rate=int(s["sample_rate"]), channels=int(s["channels"])))
            except (KeyError, TypeError, ValueError) as exc:
                raise MediaError(f"{path}: unreadable audio stream info: {exc}") from exc

    try:
        return MediaManifest(
            path=str(path),
            fingerprint=fingerprint,
            container=str(fmt.get("format_name", "unknown")),
            size_bytes=size_bytes,
            duration=duration,
            video=VideoInfo(
                codec=v.get("codec_name", "unknown"),
                width=int(v["width"]),
                height=int(v["height"]),
                fps=f"{rate.numerator}/{rate.denominator}",
                nb_frames=nb_frames,
            ),
            audio=audio,
            probed_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise MediaError(f"{path}: incomplete video stream info: {exc}") from exc


def probe_media(path: Path, *, ffprobe: str = "ffprobe") -> MediaManifest:
    path = path.resolve()
    if not path.is_file():
        raise MediaError(f"not a file: {path}")
    data = _run_ffprobe(path, ffprobe)
    return manifest_from_ffprobe(data, path=path, fingerprint=fingerprint_file(path), size_bytes=path.stat().st_size)


@dataclass(frozen=True)
class AudioFileInfo:
    duration: float
    sample_rate: int


def probe_audio(path: Path, *, ffprobe: str = "ffprobe") -> AudioFileInfo:
    """Measured facts about an audio file (commentary, sound effect)."""
    data = _run_ffprobe(path, ffprobe)
    audio = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    if audio is None:
        raise MediaError(f"{path} has no audio stream")
    try:
        dur = float(data["format"]["duration"])
        sr = int(audio["sample_rate"])
    except (KeyError, TypeError, ValueError) as exc:
        raise MediaError(f"cannot determine the duration of {path}") from exc
    if dur <= 0:
        raise MediaError(f"{path} has zero duration")
    return AudioFileInfo(duration=dur, sample_rate=sr)


def probe_audio_duration(path: Path, *, ffprobe: str = "ffprobe") -> float:
    return probe_audio(path, ffprobe=ffprobe).duration
