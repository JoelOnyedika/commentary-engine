"""Time-aligned transcript: the timing is the point, not just the words."""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Word(BaseModel):
    model_config = ConfigDict(extra="forbid")
    word: str
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    probability: float | None = None


class Segment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: int
    text: str
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    words: list[Word] = []


class Transcript(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int = 1
    language: str | None = None
    duration: float = Field(gt=0)
    segments: list[Segment]

    @model_validator(mode="after")
    def _ordered(self) -> "Transcript":
        prev_start = 0.0
        for seg in self.segments:
            if seg.end < seg.start:
                raise ValueError(f"segment {seg.id}: end {seg.end} is before start {seg.start}")
            if seg.start + 1e-6 < prev_start:
                raise ValueError(f"segment {seg.id}: starts at {seg.start}, before the previous segment ({prev_start})")
            prev_start = seg.start
            last = seg.start - 1e-6
            for w in seg.words:
                if w.end < w.start or w.start + 1e-6 < last:
                    raise ValueError(f"segment {seg.id}: word {w.word!r} has out-of-order timestamps")
                last = w.start
        return self

    def check_within(self, media_duration: float, tolerance: float = 1.0) -> None:
        """Raise if any timestamp lies beyond the media (a sign of a wrong/foreign transcript)."""
        for seg in self.segments:
            if seg.end > media_duration + tolerance:
                raise ValueError(f"segment {seg.id} ends at {seg.end:.2f}s but the media is only {media_duration:.2f}s long")

    @property
    def word_count(self) -> int:
        return sum(len(s.words) if s.words else len(s.text.split()) for s in self.segments)
