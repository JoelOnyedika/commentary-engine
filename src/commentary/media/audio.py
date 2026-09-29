"""Audio extraction for transcription."""
from __future__ import annotations

import os
from pathlib import Path

from commentary.errors import MediaError, ToolError
from commentary.media.tools import run_tool


def extract_audio_16k(source: Path, out: Path, *, ffmpeg: str) -> None:
    """Decode the first audio stream to 16 kHz mono WAV (what speech models want). Source is untouched."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".partial.wav")
    argv = [ffmpeg, "-hide_banner", "-nostdin", "-nostats", "-loglevel", "error", "-y", "-i", str(source),
            "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(tmp)]
    try:
        run_tool(argv)
    except ToolError as exc:
        raise MediaError(f"could not extract audio from {source}: {exc}") from exc
    os.replace(tmp, out)
