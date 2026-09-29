"""Argument builders are pure: check the shape and, above all, that nothing unsafe can get in."""
from fractions import Fraction
from pathlib import Path

import pytest

from commentary.config import RenderConfig, RenderProfile
from commentary.render import ffmpeg as fb
from commentary.render.plan import AudioSegment, Overlay, RenderPlan, VideoSegment

RC = RenderConfig()


def profile(**kw):
    return RenderProfile(**{"width": 640, "height": 360, **kw})


def small_plan(overlays=()):
    return RenderPlan(
        fps=Fraction(30), sample_rate=48000, channels=2, width=640, height=360,
        video=(VideoSegment(0, "source", 60, Fraction(0), 0), VideoSegment(1, "freeze", 30, Fraction(59 * 2 - 1, 60), 60)),
        audio=(AudioSegment(0, "source", 96000, Fraction(0)), AudioSegment(1, "silence", 48000, Fraction(0))),
        overlays=tuple(overlays), total_frames=90, total_samples=144000,
    )


def test_fmt_seconds_floors_never_rounds_up():
    assert fb.fmt_seconds(Fraction(1, 3)) == "0.333333"
    assert fb.fmt_seconds(Fraction(2, 3)) == "0.666666"
    assert fb.fmt_seconds(Fraction(0)) == "0.000000"


def test_fit_filters():
    contain = fb.fit_filter(profile(fit="contain"))
    assert "force_original_aspect_ratio=decrease" in contain and "pad=640:360" in contain
    cover = fb.fit_filter(profile(fit="cover", focal_x=0.25))
    assert "force_original_aspect_ratio=increase" in cover and "crop=640:360:(iw-ow)*0.2500" in cover
    assert contain.endswith("setsar=1,format=yuv420p") and cover.endswith("setsar=1,format=yuv420p")


@pytest.mark.parametrize("fps, ts", [("30", 10020), ("30000/1001", 30000), ("25", 10000), ("24000/1001", 24000)])
def test_track_timescale_is_an_integer_number_of_ticks_per_frame(fps, ts):
    p = profile(fps=fps)
    args = fb._encode_args(RC, p)
    assert args[args.index("-video_track_timescale") + 1] == str(ts)
    fr = p.frame_rate
    assert (Fraction(ts) / fr).denominator == 1


def test_video_commands_are_string_lists_with_frame_limits():
    seg = VideoSegment(0, "source", 60, Fraction(59, 60), 0)
    for builder in (fb.source_segment_cmd, fb.freeze_segment_cmd):
        cmd = builder("ffmpeg", source=Path("/v/in.mp4"), seg=seg, out=Path("/w/out.mp4"), render=RC, profile=profile())
        assert all(isinstance(a, str) and "\x00" not in a for a in cmd)
        assert cmd[cmd.index("-frames:v") + 1] == "60"
        assert cmd[cmd.index("-ss") + 1] == "0.983333" and cmd[-1] == "/w/out.mp4"


def test_no_seek_flag_when_seek_is_zero():
    seg = VideoSegment(0, "source", 60, Fraction(0), 0)
    assert "-ss" not in fb.source_segment_cmd("ffmpeg", source=Path("a.mp4"), seg=seg, out=Path("o.mp4"), render=RC, profile=profile())


def test_thread_setting_is_passed_through():
    seg = VideoSegment(0, "source", 60, Fraction(0), 0)
    rc = RenderConfig(ffmpeg_threads=2)
    cmd = fb.source_segment_cmd("ffmpeg", source=Path("a.mp4"), seg=seg, out=Path("o.mp4"), render=rc, profile=profile())
    assert cmd[cmd.index("-threads") + 1] == "2"


def test_audio_graph_without_overlays_has_no_mixer():
    cmd = fb.audio_mix_cmd("ffmpeg", source=Path("/v/in.mp4"), plan=small_plan(), out=Path("/w/a.wav"))
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "amix" not in graph and "concat=n=2:v=0:a=1[aout]" in graph and "anullsrc" in graph
    assert cmd[cmd.index("-map") + 1] == "[aout]"


def test_audio_graph_with_overlays_is_sample_exact_and_not_normalised():
    ov = [Overlay("commentary", "commentary/a.wav", Path("/p/commentary/a.wav"), 120000, 1.0, 1.0),
          Overlay("sfx", "impact", Path("/s/i.wav"), 96000, 0.6, 0.2)]
    cmd = fb.audio_mix_cmd("ffmpeg", source=Path("/v/in.mp4"), plan=small_plan(ov), out=Path("/w/a.wav"))
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "adelay=120000S|120000S" in graph and "adelay=96000S|96000S" in graph
    assert "amix=inputs=3:duration=first:normalize=0" in graph
    assert "level=0" in graph                                   # limiter must not re-level the mix
    assert "volume=0.6000" in graph


def test_concat_list_rejects_unsafe_names():
    assert fb.concat_list_text(["v0000_source_ab12.mp4"]) == "file 'v0000_source_ab12.mp4'\n"
    for bad in ["a'b.mp4", "../x.mp4", "a b.mp4", "x;y.mp4"]:
        with pytest.raises(ValueError):
            fb.concat_list_text([bad])


def test_llm_text_can_never_reach_a_command_line():
    """Scripts are data for captions/TTS. Build a plan whose script is hostile and check argv."""
    from commentary.config import SoundEffectsConfig
    from commentary.domain.media import AudioInfo, MediaManifest, VideoInfo
    from commentary.domain.timeline import Timeline
    from commentary.render.plan import build_plan

    root = Path("/proj")
    hostile = "'; rm -rf / #  $(reboot) `x` -filter_complex evil"
    tl = Timeline.model_validate({"events": [
        {"type": "PAUSE_SOURCE", "at": 2, "duration": 2},
        {"type": "COMMENTARY", "at": 2, "duration": 1, "audio": "commentary/a.wav", "script": hostile}]})
    man = MediaManifest(path="/x.mp4", fingerprint="f", container="mp4", size_bytes=1, duration=6,
                        video=VideoInfo(codec="h264", width=640, height=360, fps="30/1"),
                        audio=[AudioInfo(codec="aac", sample_rate=48000, channels=2)], probed_at="t")
    prof = profile()
    plan = build_plan(timeline=tl, manifest=man, profile=prof, render=RC, sfx=SoundEffectsConfig(), project_root=root,
                      sfx_paths={}, audio_durations={root / "commentary/a.wav": 1.0})
    cmds = [fb.audio_mix_cmd("ffmpeg", source=Path(man.path), plan=plan, out=Path("a.wav")),
            fb.mux_cmd("ffmpeg", video=Path("v.mp4"), audio=Path("a.wav"), out=Path("o.mp4"), render=RC, plan=plan)]
    for seg in plan.video:
        b = fb.source_segment_cmd if seg.kind == "source" else fb.freeze_segment_cmd
        cmds.append(b("ffmpeg", source=Path(man.path), seg=seg, out=Path("o.mp4"), render=RC, profile=prof))
    for cmd in cmds:
        assert not any("rm -rf" in a or "reboot" in a or "evil" in a for a in cmd)
