"""Real renders. Source video: red 0-2s, green 2-4s, blue 4-6s @30fps, 440 Hz tone.

Timeline used by most tests (source time -> output time):
  pause A at 2.0s for 2.0s  (output 2.0-4.0):  impact SFX at start, 880 Hz commentary at +0.5s for 1.0s
  pause B at 4.0s for 1.0s  (output 6.0-7.0):  660 Hz commentary at +0.25s for 0.5s
Output is 9.0s = 270 frames: red 0-4s (freeze from 2s), green 4-7s (freeze from 6s), blue 7-9s.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest

from commentary.app import services
from commentary.domain.timeline import Timeline
from commentary.errors import ProjectError, RenderError, TimelineError
from commentary.media.probe import fingerprint_file
from commentary.render.validate import validate_output
from commentary.storage.db import ProjectDB

from conftest import make_config
from helpers import dominant_colour, dominant_freq, make_rgb_source, pixel_at_frame, read_audio, rms, window, write_tone

pytestmark = pytest.mark.media

TIMELINE = {"version": 1, "events": [
    {"type": "PAUSE_SOURCE", "at": 2.0, "duration": 2.0},
    {"type": "SOUND_EFFECT", "at": 2.0, "intent": "impact"},
    {"type": "COMMENTARY", "at": 2.0, "offset": 0.5, "duration": 1.0, "audio": "commentary/c1.wav", "script": "Hold on..."},
    {"type": "PAUSE_SOURCE", "at": 4.0, "duration": 1.0},
    {"type": "COMMENTARY", "at": 4.0, "offset": 0.25, "duration": 0.5, "audio": "commentary/c2.wav"},
]}


@pytest.fixture(scope="session")
def rgb_source(tmp_path_factory) -> Path:
    return make_rgb_source(tmp_path_factory.mktemp("src") / "rgb.mp4")


@pytest.fixture
def env(tmp_path, rgb_source):
    """A created project with commentary audio in place and a timeline file ready."""
    sfx = write_tone(tmp_path / "impact.wav", 1500, 0.2)
    cfg = make_config(tmp_path, sfx=sfx)
    ws = services.create_project(str(rgb_source), name="demo", config=cfg)
    write_tone(ws.root / "commentary" / "c1.wav", 880, 1.0)
    write_tone(ws.root / "commentary" / "c2.wav", 660, 0.5)
    tl = tmp_path / "timeline.json"
    tl.write_text(json.dumps(TIMELINE), encoding="utf-8")
    return cfg, ws, tl


def test_freeze_resume_and_audio_land_exactly_where_the_timeline_says(env, tmp_path, rgb_source):
    cfg, ws, tl = env
    res = services.render_project(ws, cfg, timeline_file=tl, profile_name="t169")
    assert res.status == "ran" and all(c.passed for c in res.checks), [c for c in res.checks if not c.passed]
    out = res.output
    assert res.plan.total_frames == 270

    # video: frame-exact colours around every cut. Freeze = last frame the viewer saw, resume = next frame.
    expect = {0: "red", 59: "red", 60: "red", 119: "red",          # play, then freeze on red (pause A)
              120: "green", 179: "green",                            # resume: green plays
              180: "green", 209: "green",                            # pause B freezes on green
              210: "blue", 269: "blue"}                              # resume: blue plays
    got = {n: dominant_colour(pixel_at_frame(out, n)) for n in expect}
    assert got == expect

    # audio
    sr, a = read_audio(out, tmp_path)
    f = lambda x, y: dominant_freq(a, sr, x, y)
    assert abs(f(0.3, 1.7) - 440) < 15                 # source plays
    assert abs(f(2.03, 2.17) - 1500) < 30              # impact SFX at pause start
    assert f(2.3, 2.45) is None                        # silence before commentary
    assert abs(f(2.6, 3.4) - 880) < 20                 # commentary A
    assert f(3.6, 3.95) is None                        # silence after it, still paused
    assert abs(f(4.2, 5.8) - 440) < 15                 # source resumes where it left off
    assert f(6.05, 6.2) is None
    assert abs(f(6.3, 6.7) - 660) < 20                 # commentary B (output time, not source time)
    assert f(6.8, 6.95) is None
    assert abs(f(7.2, 8.8) - 440) < 15
    # the limiter/mixer must not change the source's level: compare with the source file itself
    (tmp_path / "src").mkdir()
    ssr, src_a = read_audio(rgb_source, tmp_path / "src")
    ratio = rms(window(a, sr, 0.3, 1.7)) / rms(window(src_a, ssr, 0.3, 1.7))
    assert 0.9 < ratio < 1.1, ratio


def test_9_16_profile_from_same_timeline(env, tmp_path):
    cfg, ws, tl = env
    res = services.render_project(ws, cfg, timeline_file=tl, profile_name="t916")
    assert all(c.passed for c in res.checks)
    assert dominant_colour(pixel_at_frame(res.output, 100)) == "red"
    assert dominant_colour(pixel_at_frame(res.output, 200)) == "green"
    ok = validate_output(res.output, plan=res.plan, profile=cfg.get_profile("t916")[1], ffprobe="ffprobe")
    assert all(c.passed for c in ok)


def test_validator_catches_wrong_output(env):
    cfg, ws, tl = env
    res = services.render_project(ws, cfg, timeline_file=tl, profile_name="t169")
    other = cfg.get_profile("t916")[1]
    failed = {c.name for c in validate_output(res.output, plan=res.plan, profile=other, ffprobe="ffprobe") if not c.passed}
    assert "dimensions" in failed
    missing = validate_output(ws.root / "nope.mp4", plan=res.plan, profile=other, ffprobe="ffprobe")
    assert not missing[0].passed


def test_second_render_is_cached_and_changes_reencode_only_what_changed(env, tmp_path):
    cfg, ws, tl = env
    first = services.render_project(ws, cfg, timeline_file=tl, profile_name="t169")
    assert first.stats.segments_encoded == 5

    again = services.render_project(ws, cfg, profile_name="t169")
    assert again.status == "cached"

    forced = services.render_project(ws, cfg, profile_name="t169", force=True)
    assert forced.status == "ran" and forced.stats.segments_encoded == 0 and forced.stats.segments_reused == 5

    # lengthen pause B: only that freeze segment differs; everything else is reused
    data = json.loads(json.dumps(TIMELINE))
    data["events"][3]["duration"] = 1.5
    tl2 = tmp_path / "tl2.json"
    tl2.write_text(json.dumps(data), encoding="utf-8")
    changed = services.render_project(ws, cfg, timeline_file=tl2, profile_name="t169")
    assert changed.status == "ran" and changed.plan.total_frames == 285
    assert (changed.stats.segments_encoded, changed.stats.segments_reused) == (1, 4)
    assert all(c.passed for c in changed.checks)


def test_original_source_is_never_modified(env, rgb_source):
    cfg, ws, tl = env
    before = hashlib.sha256(rgb_source.read_bytes()).hexdigest()
    mtime = rgb_source.stat().st_mtime_ns
    services.render_project(ws, cfg, timeline_file=tl, profile_name="t169")
    assert hashlib.sha256(rgb_source.read_bytes()).hexdigest() == before
    assert rgb_source.stat().st_mtime_ns == mtime


def test_source_changed_since_ingest_is_refused(env, tmp_path):
    cfg, ws, tl = env
    copy = tmp_path / "copy.mp4"
    src = Path(json.loads(ws.manifest_path.read_text())["path"])
    shutil.copy(src, copy)
    ws2 = services.create_project(str(copy), name="copy", config=cfg)
    with open(copy, "ab") as fh:
        fh.write(b"\0" * 10)
    with pytest.raises(ProjectError, match="changed since"):
        services.render_project(ws2, cfg, timeline_file=tl, dry_run=True)


def test_source_without_audio_track(tmp_path):
    src = make_rgb_source(tmp_path / "silent.mp4", with_audio=False)
    cfg = make_config(tmp_path, sfx=write_tone(tmp_path / "impact.wav", 1500, 0.2))
    ws = services.create_project(str(src), name="silent", config=cfg)
    write_tone(ws.root / "commentary" / "c1.wav", 880, 1.0)
    write_tone(ws.root / "commentary" / "c2.wav", 660, 0.5)
    tl = tmp_path / "t.json"
    tl.write_text(json.dumps(TIMELINE), encoding="utf-8")
    res = services.render_project(ws, cfg, timeline_file=tl, profile_name="t169")
    assert all(c.passed for c in res.checks)
    sr, a = read_audio(res.output, tmp_path)
    assert dominant_freq(a, sr, 0.3, 1.7) is None                   # nothing to play from the source
    assert abs(dominant_freq(a, sr, 2.6, 3.4) - 880) < 20           # commentary still lands


@pytest.mark.parametrize("src_fps, profile, pause_at", [(25, "t169", 1.0), (30, "t2997", 2.0)])
def test_frame_rate_conversion_is_frame_exact(tmp_path, src_fps, profile, pause_at):
    src = make_rgb_source(tmp_path / "s.mp4", fps=src_fps, seconds_each=1)     # 3 s
    cfg = make_config(tmp_path)
    ws = services.create_project(str(src), name="fps", config=cfg)
    tl = tmp_path / "t.json"
    tl.write_text(json.dumps({"events": [{"type": "PAUSE_SOURCE", "at": pause_at, "duration": 1.0}]}), encoding="utf-8")
    res = services.render_project(ws, cfg, timeline_file=tl, profile_name=profile)
    assert all(c.passed for c in res.checks), [c for c in res.checks if not c.passed]
    # colour before the pause is frozen through the pause
    k = res.plan.video[1].out_start_frame
    assert pixel_at_frame(res.output, k - 1) is not None
    assert dominant_colour(pixel_at_frame(res.output, k)) == dominant_colour(pixel_at_frame(res.output, k - 1))


def test_bad_timelines_fail_before_ffmpeg_runs(env, tmp_path):
    cfg, ws, tl = env
    (ws.root / "commentary" / "c1.wav").unlink()
    with pytest.raises(TimelineError, match="audio file not found"):
        services.render_project(ws, cfg, timeline_file=tl, profile_name="t169")
    write_tone(ws.root / "commentary" / "c1.wav", 880, 1.4)          # timeline says 1.0s
    with pytest.raises(TimelineError, match="rebuild the timeline"):
        services.render_project(ws, cfg, profile_name="t169")
    assert not (ws.render_dir / "work").exists()


def test_ffmpeg_failure_is_recorded_and_the_render_can_resume(env):
    cfg, ws, tl = env
    broken = cfg.model_copy(deep=True)
    broken.tools.ffmpeg = "definitely-not-ffmpeg"
    with pytest.raises(RenderError, match="failed"):
        services.render_project(ws, broken, timeline_file=tl, profile_name="t169")
    with ProjectDB(ws.db_path) as db:
        rec = db.get_stage("render:t169")
    assert rec.status == "failed" and "not found" in rec.error
    ok = services.render_project(ws, cfg, profile_name="t169")
    assert ok.status == "ran" and all(c.passed for c in ok.checks)
    assert services.project_status(ws)["stages"][-1]["status"] == "done"


def test_render_manifest_is_written_for_debugging(env):
    cfg, ws, tl = env
    res = services.render_project(ws, cfg, timeline_file=tl, profile_name="t169")
    m = json.loads(res.manifest_path.read_text())
    assert m["plan"]["total_frames"] == 270 and m["timeline_hash"] == Timeline.model_validate(TIMELINE).content_hash()
    assert all(v["passed"] for v in m["validation"]) and len(m["plan"]["video_segments"]) == 5


def test_cli_create_dry_run_render_and_clean_errors(tmp_path, rgb_source):
    from click.testing import CliRunner
    from commentary.cli import cli

    cfgfile = tmp_path / "c.yaml"
    cfgfile.write_text(f"project: {{output_directory: {tmp_path / 'p'}}}\nprofiles:\n  t169: {{width: 640, height: 360}}\n", encoding="utf-8")
    run = CliRunner()
    r = run.invoke(cli, ["--config", str(cfgfile), "create", str(rgb_source), "--name", "cli"])
    assert r.exit_code == 0 and "project:" in r.output
    tl = tmp_path / "t.json"
    tl.write_text(json.dumps({"events": [{"type": "PAUSE_SOURCE", "at": 2, "duration": 1}]}), encoding="utf-8")
    r = run.invoke(cli, ["--config", str(cfgfile), "render", "cli", "--timeline", str(tl), "--profile", "t169", "--dry-run"])
    assert r.exit_code == 0 and "plan OK: 210 frames" in r.output
    r = run.invoke(cli, ["--config", str(cfgfile), "render", "no-such-project"])
    assert r.exit_code == 2 and "not a project" in r.output and "Traceback" not in r.output
    r = run.invoke(cli, ["--config", str(cfgfile), "create", "https://youtu.be/x"])
    assert r.exit_code == 2 and "not implemented yet" in r.output
