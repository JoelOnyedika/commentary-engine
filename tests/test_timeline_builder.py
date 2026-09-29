from pathlib import Path

import pytest

from commentary.config import AppConfig, CommentaryConfig, RenderConfig, RenderProfile, SoundEffectsConfig
from commentary.domain.analysis import ReactionType
from commentary.domain.commentary import CommentaryItem
from commentary.domain.media import AudioInfo, MediaManifest, VideoInfo
from commentary.domain.timeline import Commentary, PauseSource, SoundEffect, SoundIntent
from commentary.intelligence.timeline_builder import build_timeline
from commentary.render.plan import build_plan

CFG = CommentaryConfig()


def voiced(i, at, dur, reaction=ReactionType.CHALLENGE):
    return CommentaryItem(id=f"commentary_{i:03d}", chunk_id=f"chunk_{i:04d}", source_timestamp=at, reaction_type=reaction, reason="r",
                          commentary_value=8, script="one two three", value_added="a b c", word_count=3, duration_estimate=1.0,
                          audio=f"commentary/commentary_{i:03d}_abcd1234.wav", audio_duration=dur)


def test_pause_is_lead_in_plus_measured_audio_plus_tail():
    t = build_timeline([voiced(1, 5.72, 3.4567)], CFG, available_sounds=set())
    pause, com = t.events
    assert isinstance(pause, PauseSource) and isinstance(com, Commentary)
    assert com.offset == CFG.lead_in_seconds and com.duration == pytest.approx(3.457)          # rounded UP, never down
    assert pause.duration == pytest.approx(CFG.lead_in_seconds + 3.457 + CFG.tail_seconds)
    assert pause.at == 5.72 and com.at == 5.72


def test_sound_effect_only_when_an_asset_exists_for_that_intent():
    with_sfx = build_timeline([voiced(1, 5.0, 2.0)], CFG, available_sounds={SoundIntent.IMPACT})
    assert [type(e) for e in with_sfx.events] == [PauseSource, SoundEffect, Commentary]
    assert with_sfx.events[1].intent == SoundIntent.IMPACT
    without = build_timeline([voiced(1, 5.0, 2.0)], CFG, available_sounds=set())
    assert [type(e) for e in without.events] == [PauseSource, Commentary]
    silent_reaction = build_timeline([voiced(1, 5.0, 2.0, ReactionType.EXPLAIN)], CFG, available_sounds={SoundIntent.IMPACT})
    assert [type(e) for e in silent_reaction.events] == [PauseSource, Commentary]


def test_events_are_time_ordered_and_empty_is_valid():
    t = build_timeline([voiced(2, 30.0, 2.0), voiced(1, 10.0, 2.0)], CFG, available_sounds=set())
    assert [e.at for e in t.pauses] == [10.0, 30.0]
    assert build_timeline([], CFG, available_sounds=set()).events == ()


def test_unvoiced_commentary_cannot_enter_a_timeline():
    bad = voiced(1, 5.0, 2.0).model_copy(update={"audio": None, "audio_duration": None})
    with pytest.raises(ValueError, match="no synthesized audio"):
        build_timeline([bad], CFG, available_sounds=set())


def test_generated_timeline_is_accepted_by_the_renderer_planner():
    """The intelligence layer and the M1 renderer agree on the format, including the 'fits inside its pause' rule."""
    items = [voiced(1, 5.72, 3.4567), voiced(2, 15.72, 7.7011)]
    t = build_timeline(items, CFG, available_sounds=set())
    man = MediaManifest(path="/x.mp4", fingerprint="f", container="mp4", size_bytes=1, duration=30.0,
                        video=VideoInfo(codec="h264", width=640, height=360, fps="30/1"),
                        audio=[AudioInfo(codec="aac", sample_rate=48000, channels=2)], probed_at="t")
    root = Path("/proj")
    durations = {root / i.audio: i.audio_duration for i in items}
    plan = build_plan(timeline=t, manifest=man, profile=RenderProfile(width=640, height=360), render=RenderConfig(),
                      sfx=SoundEffectsConfig(), project_root=root, sfx_paths={}, audio_durations=durations)
    assert len(plan.overlays) == 2 and plan.total_frames > 900
