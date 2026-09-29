"""The canonical, renderer-independent editing timeline.

The timeline says *what should happen*, never *how FFmpeg does it*.

All ``at`` values are **source time** (seconds into the original video).
Output time is derived: every pause pushes later material back by its duration.
That keeps the file easy to write by hand and easy for the intelligence layer to
generate, because it never has to do output-time arithmetic.

Events in this version:

* ``PAUSE_SOURCE``  - freeze the source on its last shown frame for ``duration`` s.
* ``COMMENTARY``    - play an audio file inside a pause, ``offset`` s after it starts.
* ``SOUND_EFFECT``  - play a configured sound (by semantic ``intent``) inside a pause.

``PLAY_SOURCE`` / ``RESUME_SOURCE`` are deliberately *not* stored: they are fully
determined by the pauses, and storing them would only allow the file to
contradict itself. The render planner derives them.
"""
from __future__ import annotations

import hashlib
import json
import math
from enum import Enum
from pathlib import Path
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from commentary.errors import TimelineError
from commentary.paths import safe_relative_path

EPS = 1e-6


class SoundIntent(str, Enum):
    IMPACT = "impact"
    POP = "pop"
    TRANSITION = "transition"
    EMPHASIS = "emphasis"
    SURPRISE = "surprise"
    COMEDIC = "comedic"
    NOTIFICATION = "notification"
    WHOOSH = "whoosh"


class _Event(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PauseSource(_Event):
    type: Literal["PAUSE_SOURCE"] = "PAUSE_SOURCE"
    at: float = Field(ge=0, allow_inf_nan=False)
    duration: float = Field(gt=0, allow_inf_nan=False)


class Commentary(_Event):
    type: Literal["COMMENTARY"] = "COMMENTARY"
    at: float = Field(ge=0, allow_inf_nan=False)
    offset: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    # Measured length of the audio file (not an estimate); verified at render time.
    duration: float = Field(gt=0, allow_inf_nan=False)
    audio: str  # project-relative path
    script: str = ""

    @field_validator("audio")
    @classmethod
    def _audio_is_safe(cls, value: str) -> str:
        try:
            return safe_relative_path(value)
        except ValueError as exc:
            raise ValueError(f"unsafe audio path {value!r}: {exc}") from exc


class SoundEffect(_Event):
    type: Literal["SOUND_EFFECT"] = "SOUND_EFFECT"
    at: float = Field(ge=0, allow_inf_nan=False)
    offset: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    intent: SoundIntent


Event = Annotated[Union[PauseSource, Commentary, SoundEffect], Field(discriminator="type")]


class Timeline(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1] = 1
    events: tuple[Event, ...] = ()

    @model_validator(mode="after")
    def _check_structure(self) -> "Timeline":
        last_at = -1.0
        for i, ev in enumerate(self.events):
            if ev.at + EPS < last_at:
                raise ValueError(
                    f"events[{i}] ({ev.type} at={ev.at}) is out of order: events must be "
                    f"sorted by 'at' (previous event was at {last_at})"
                )
            last_at = max(last_at, ev.at)

        pauses: list[PauseSource] = []
        for i, ev in enumerate(self.events):
            if isinstance(ev, PauseSource):
                if any(math.isclose(ev.at, p.at, abs_tol=EPS) for p in pauses):
                    raise ValueError(f"events[{i}]: two PAUSE_SOURCE events at the same time ({ev.at})")
                pauses.append(ev)

        placed: dict[float, list[tuple[float, float, int]]] = {}
        for i, ev in enumerate(self.events):
            if isinstance(ev, PauseSource):
                continue
            pause = _find_pause(pauses, ev.at)
            if pause is None:
                raise ValueError(
                    f"events[{i}] ({ev.type} at={ev.at}) has no PAUSE_SOURCE at the same time; "
                    "commentary and sound effects live inside a pause"
                )
            if isinstance(ev, Commentary):
                end = ev.offset + ev.duration
                if end > pause.duration + EPS:
                    raise ValueError(
                        f"events[{i}] (COMMENTARY at={ev.at}) needs {end:.3f}s "
                        f"(offset {ev.offset} + duration {ev.duration}) but the pause is only "
                        f"{pause.duration}s long"
                    )
                placed.setdefault(pause.at, []).append((ev.offset, end, i))
        for at, spans in placed.items():
            spans.sort()
            for (s1, e1, i1), (s2, e2, i2) in zip(spans, spans[1:]):
                if s2 < e1 - EPS:
                    raise ValueError(
                        f"events[{i1}] and events[{i2}]: commentary overlaps inside the pause at {at}s"
                    )
        return self

    # -- convenience accessors -------------------------------------------------
    @property
    def pauses(self) -> tuple[PauseSource, ...]:
        return tuple(sorted((e for e in self.events if isinstance(e, PauseSource)), key=lambda p: p.at))

    def commentary_for(self, pause: PauseSource) -> tuple[Commentary, ...]:
        return tuple(e for e in self.events if isinstance(e, Commentary) and math.isclose(e.at, pause.at, abs_tol=EPS))

    def sound_effects_for(self, pause: PauseSource) -> tuple[SoundEffect, ...]:
        return tuple(e for e in self.events if isinstance(e, SoundEffect) and math.isclose(e.at, pause.at, abs_tol=EPS))

    def content_hash(self) -> str:
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _find_pause(pauses: list[PauseSource], at: float) -> PauseSource | None:
    for p in pauses:
        if math.isclose(p.at, at, abs_tol=EPS):
            return p
    return None


def load_timeline(path: Path) -> Timeline:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise TimelineError(f"cannot read timeline {path}: {exc}") from exc
    try:
        return Timeline.model_validate_json(raw)
    except ValidationError as exc:
        raise TimelineError(f"invalid timeline {path}:\n{_format_validation_error(exc)}") from exc


def _format_validation_error(exc: ValidationError) -> str:
    lines = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"]) or "<root>"
        lines.append(f"  - {loc}: {err['msg']}")
    return "\n".join(lines)
