import sys

import pytest

from commentary.errors import MediaError, ToolError
from commentary.media.probe import manifest_from_ffprobe
from commentary.media.tools import run_tool
from pathlib import Path

GOOD = {
    "format": {"format_name": "mov,mp4", "duration": "6.000000"},
    "streams": [
        {"codec_type": "video", "codec_name": "h264", "width": 640, "height": 360, "avg_frame_rate": "30000/1001", "r_frame_rate": "30000/1001", "nb_frames": "180"},
        {"codec_type": "audio", "codec_name": "aac", "sample_rate": "48000", "channels": 2},
    ],
}


def parse(data):
    return manifest_from_ffprobe(data, path=Path("/x/a.mp4"), fingerprint="abc", size_bytes=10)


def test_manifest_fields():
    m = parse(GOOD)
    assert (m.duration, m.video.width, m.video.height, m.video.fps, m.video.nb_frames) == (6.0, 640, 360, "30000/1001", 180)
    assert m.audio[0].sample_rate == 48000 and m.audio[0].channels == 2 and m.has_audio


def test_no_audio_is_fine_and_reported():
    d = {**GOOD, "streams": GOOD["streams"][:1]}
    assert parse(d).has_audio is False


def test_cover_art_is_not_the_video_stream():
    art = {"codec_type": "video", "codec_name": "mjpeg", "width": 9, "height": 9, "avg_frame_rate": "0/0", "disposition": {"attached_pic": 1}}
    with pytest.raises(MediaError, match="no video stream"):
        parse({**GOOD, "streams": [art, GOOD["streams"][1]]})


def test_frame_rate_falls_back_to_r_frame_rate():
    v = {**GOOD["streams"][0], "avg_frame_rate": "0/0", "r_frame_rate": "25/1"}
    assert parse({**GOOD, "streams": [v]}).video.fps == "25/1"


@pytest.mark.parametrize("mutate, msg", [
    (lambda d: d["format"].update(duration="0"), "duration"),
    (lambda d: d["format"].pop("duration"), "duration"),
    (lambda d: d.update(streams=[]), "no video stream"),
    (lambda d: d["streams"][0].update(avg_frame_rate="0/0", r_frame_rate="0/0"), "frame rate"),
])
def test_bad_media_is_rejected_clearly(mutate, msg):
    import copy
    d = copy.deepcopy(GOOD)
    mutate(d)
    with pytest.raises(MediaError, match=msg):
        parse(d)


def test_run_tool_never_uses_a_shell():
    hostile = "; echo pwned $(whoami) `id` | cat"
    out = run_tool([sys.executable, "-c", "import sys; print(sys.argv[1])", hostile]).stdout.strip()
    assert out == hostile


def test_run_tool_failure_carries_stderr_tail():
    with pytest.raises(ToolError) as e:
        run_tool([sys.executable, "-c", "import sys; sys.stderr.write('boom line\\n'); sys.exit(3)"])
    assert e.value.returncode == 3 and "boom line" in str(e.value)


def test_run_tool_missing_executable_points_at_config():
    with pytest.raises(ToolError, match="tools.ffmpeg"):
        run_tool(["definitely-not-a-real-binary-xyz"])


@pytest.mark.parametrize("bad", [[], ["a", 3], ["a\x00b"]])
def test_run_tool_rejects_bad_argv(bad):
    with pytest.raises(ValueError):
        run_tool(bad)
