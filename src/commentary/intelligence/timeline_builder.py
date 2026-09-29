"""Commentary with measured audio -> the canonical timeline the renderer already understands."""
from __future__ import annotations

import math

from commentary.config import CommentaryConfig
from commentary.domain.commentary import CommentaryItem
from commentary.domain.timeline import Commentary, PauseSource, SoundEffect, SoundIntent, Timeline
from commentary.logging_setup import get_logger

_log = get_logger("TIMELINE")


def _ceil3(x: float) -> float:
    return math.ceil(x * 1000 - 1e-9) / 1000


def build_timeline(items: list[CommentaryItem], cfg: CommentaryConfig, *, available_sounds: set[SoundIntent]) -> Timeline:
    """Pause length = lead-in + MEASURED audio + tail. Estimates never reach the timeline."""
    events: list = []
    for item in sorted(items, key=lambda i: i.source_timestamp):
        if item.audio is None or item.audio_duration is None:
            raise ValueError(f"{item.id} has no synthesized audio yet")
        at = round(item.source_timestamp, 3)
        speech = _ceil3(item.audio_duration)
        events.append(PauseSource(at=at, duration=_ceil3(cfg.lead_in_seconds + speech + cfg.tail_seconds)))
        intent = cfg.reaction_sounds.get(item.reaction_type)
        if intent is not None and intent in available_sounds:
            events.append(SoundEffect(at=at, offset=0.0, intent=intent))
        elif intent is not None:
            _log.info("%s: no '%s' sound configured; interrupting without one", item.id, intent.value)
        events.append(Commentary(at=at, offset=cfg.lead_in_seconds, duration=speech,
                                 audio=item.audio, script=item.script))
    return Timeline(events=tuple(events))
