"""The plan is pure maths; test the hard properties without running FFmpeg."""
from fractions import Fraction
from pathlib import Path

import pytest

from commentary.config import AppConfig, RenderConfig, RenderProfile, SoundEffectsConfig
from commentary.domain.media import AudioInfo, MediaManifest, VideoInfo
from commentary.domain.timeline import SoundIntent, Timeline
from commentary.errors import TimelineError
from commentary.render.plan import build_plan, required_audio_files

ROOT = Path("/proj")
SR = 48000


def manifest(duration=6.0, fps="30/1", audio=True) -> MediaManifest:
    return MediaManifest(
        path="/x/src.mp4", fingerprint="f", container="mp4", size_bytes=1, duration=duration,
        video=VideoInfo(codec="h264", width=640, height=360, fps=fps),
        audio=[AudioInfo(codec="aac", sample_rate=SR, channels=2)] if audio else [], probed_at="now",
    )


def timeline(*events) -> Timeline:
    return Timeline.model_validate({"events": list(events)})


def pause(at, dur):
    return {"type": "PAUSE_SOURCE", "at": at, "duration": dur}


def plan_for(tl, *, fps="30", duration=6.0, audio=True, durations=None, sfx_enabled=True, sfx_paths=None):
    sfx_paths = sfx_paths or {}
    return build_plan(
        timeline=tl, manifest=manifest(duration, audio=audio), profile=RenderProfile(width=640, height=360, fps=fps),
        render=RenderConfig(), sfx=SoundEffectsConfig(enabled=sfx_enabled), project_root=ROOT,
        sfx_paths=sfx_paths, audio_durations=durations or {},
    )


def test_two_pauses_layout():
    p = plan_for(timeline(pause(2.0, 2.0), pause(4.0, 1.0)))
    assert [(s.kind, s.frames, s.out_start_frame) for s in p.video] == [
        ("source", 60, 0), ("freeze", 60, 60), ("source", 60, 120), ("freeze", 30, 180), ("source", 60, 210)]
    assert p.total_frames == 270 and p.total_samples == 9 * SR
    assert [a.samples for a in p.audio] == [2 * SR, 2 * SR, 2 * SR, SR, 2 * SR]
    assert [a.kind for a in p.audio] == ["source", "silence", "source", "silence", "source"]


def test_freeze_shows_last_seen_frame_and_resume_starts_at_next():
    p = plan_for(timeline(pause(2.0, 2.0)))
    freeze = p.video[1]
    # pause at frame 60: freeze frame 59 (seek half a frame before it), resume from frame 60
    assert freeze.seek == (Fraction(59) - Fraction(1, 2)) / 30
    assert p.video[2].seek == (Fraction(60) - Fraction(1, 2)) / 30
    assert p.audio[2].seek == Fraction(60, 30)


def test_pause_at_start_and_at_end_leave_no_empty_segments():
    p = plan_for(timeline(pause(0.0, 1.0), pause(6.0, 1.0)))
    assert [(s.kind, s.frames) for s in p.video] == [("freeze", 30), ("source", 180), ("freeze", 30)]
    assert p.video[0].seek == 0                       # nothing was shown yet: use frame 0
    assert p.video[2].seek == (Fraction(179) - Fraction(1, 2)) / 30   # last frame of the source


def test_no_pauses_is_a_plain_transcode():
    p = plan_for(timeline())
    assert [(s.kind, s.frames) for s in p.video] == [("source", 180)]


@pytest.mark.parametrize("fps", ["30", "30000/1001", "25", "24000/1001", "60"])
def test_no_drift_over_many_awkward_pauses(fps):
    events = [pause(round(0.37 + i * 1.13, 3), round(0.51 + (i % 7) * 0.173, 3)) for i in range(45)]
    p = plan_for(timeline(*events), fps=fps, duration=60.0)
    f = Fraction(fps)
    src_frames = int((Fraction(60) * f + Fraction(1, 2)) // 1)
    pause_frames = sum(s.frames for s in p.video if s.kind == "freeze")
    assert p.total_frames == src_frames + pause_frames
    assert p.total_samples == int((Fraction(p.total_frames) * SR / f + Fraction(1, 2)) // 1)   # audio == video length
    assert sum(a.samples for a in p.audio) == p.total_samples
    assert all(s.frames > 0 for s in p.video) and all(a.samples > 0 for a in p.audio)
    starts = [s.out_start_frame for s in p.video]
    assert starts == sorted(starts)


def test_rejects_bad_pauses():
    with pytest.raises(TimelineError, match="past the end"):
        plan_for(timeline(pause(7.0, 1.0)))
    with pytest.raises(TimelineError, match="shorter than one frame"):
        plan_for(timeline(pause(1.0, 0.01)))
    with pytest.raises(TimelineError, match="same frame"):
        plan_for(timeline(pause(1.000, 1.0), pause(1.010, 1.0)))


def C(at, offset, dur, audio="commentary/c.wav"):
    return {"type": "COMMENTARY", "at": at, "offset": offset, "duration": dur, "audio": audio}


def test_overlay_positions_use_output_time():
    tl = timeline(pause(2.0, 2.0), C(2.0, 0.5, 1.0, "commentary/a.wav"), pause(4.0, 1.0), C(4.0, 0.25, 0.5, "commentary/b.wav"))
    d = {ROOT / "commentary/a.wav": 1.0, ROOT / "commentary/b.wav": 0.5}
    p = plan_for(tl, durations=d)
    # pause 1 starts at output 2.0s; pause 2 starts at output 6.0s (2s pause 1 already inserted)
    assert [o.start_sample for o in p.overlays] == [int(2.5 * SR), int(6.25 * SR)]


def test_declared_duration_must_match_measured_audio():
    tl = timeline(pause(2.0, 2.0), C(2.0, 0, 1.0))
    with pytest.raises(TimelineError, match="rebuild the timeline"):
        plan_for(tl, durations={ROOT / "commentary/c.wav": 1.4})


def test_commentary_that_does_not_fit_is_rejected():
    # Declared 1.0s in a 1.0s pause. Measured audio may differ by <=50 ms, and the pause is
    # quantised to whole frames (+1 frame of slack): 1.03s fits, 1.04s does not.
    tl = timeline(pause(2.0, 1.0), C(2.0, 0.0, 1.0))
    plan_for(tl, durations={ROOT / "commentary/c.wav": 1.03})
    with pytest.raises(TimelineError, match="needs"):
        plan_for(tl, durations={ROOT / "commentary/c.wav": 1.04})


def test_sound_effects_need_configured_assets_or_can_be_disabled():
    sfx_event = {"type": "SOUND_EFFECT", "at": 2.0, "intent": "impact"}
    tl = timeline(pause(2.0, 1.0), sfx_event)
    with pytest.raises(TimelineError, match="no asset is configured"):
        required_audio_files(tl, project_root=ROOT, sfx_enabled=True, sfx_paths={})
    assert required_audio_files(tl, project_root=ROOT, sfx_enabled=False, sfx_paths={}) == []
    p = plan_for(tl, sfx_enabled=False)
    assert p.overlays == () and "skipped" in p.notes[0]
    path = Path("/sfx/impact.wav")
    p2 = plan_for(tl, sfx_paths={SoundIntent.IMPACT: path}, durations={path: 0.2})
    assert p2.overlays[0].kind == "sfx" and 0 < p2.overlays[0].gain < 1


def test_source_without_audio_gets_silence_everywhere():
    p = plan_for(timeline(pause(2.0, 1.0)), audio=False)
    assert {a.kind for a in p.audio} == {"silence"} and p.total_samples == 7 * SR
