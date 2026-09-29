"""Media manifest: what we learned about the source file with FFprobe."""
from __future__ import annotations

from fractions import Fraction

from pydantic import BaseModel, ConfigDict, Field


class VideoInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    codec: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fps: str  # "30000/1001" style, kept exact
    nb_frames: int | None = None

    @property
    def frame_rate(self) -> Fraction:
        return Fraction(self.fps)


class AudioInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    codec: str
    sample_rate: int = Field(gt=0)
    channels: int = Field(gt=0)


class MediaManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int = 1
    path: str  # absolute path of the ORIGINAL source (never modified)
    fingerprint: str
    container: str
    size_bytes: int
    duration: float = Field(gt=0)
    video: VideoInfo
    audio: list[AudioInfo] = []
    probed_at: str

    @property
    def has_audio(self) -> bool:
        return bool(self.audio)
