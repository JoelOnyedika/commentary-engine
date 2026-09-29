"""Resumable stages.

A stage is skipped when it already finished with the *same input hash* and its
outputs are still on disk. Change the input (or pass force) and it re-runs.
Failures are recorded, then re-raised: nothing is swallowed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Generic, Literal, TypeVar

from commentary.logging_setup import get_logger
from commentary.storage.db import ProjectDB

T = TypeVar("T")
_log = get_logger("CHECKPOINT")


@dataclass(frozen=True)
class StageOutcome(Generic[T]):
    status: Literal["ran", "cached"]
    value: T | None


def run_stage(
    db: ProjectDB,
    name: str,
    input_hash: str,
    action: Callable[[], T],
    *,
    force: bool = False,
    outputs_exist: Callable[[], bool] = lambda: True,
) -> StageOutcome[T]:
    record = db.get_stage(name)
    if not force and record and record.status == "done" and record.input_hash == input_hash and outputs_exist():
        _log.info("%s: reusing previous result (inputs unchanged)", name)
        return StageOutcome("cached", None)
    if record and record.status == "failed":
        _log.info("%s: previous attempt failed (%s); retrying", name, (record.error or "").splitlines()[0] if record.error else "no detail")
    db.begin_stage(name, input_hash)
    try:
        value = action()
    except BaseException as exc:
        db.fail_stage(name, f"{type(exc).__name__}: {exc}")
        raise
    db.finish_stage(name)
    return StageOutcome("ran", value)
