import pytest
from pydantic import ValidationError

from commentary.domain.timeline import Timeline, load_timeline
from commentary.errors import TimelineError

P = {"type": "PAUSE_SOURCE", "at": 2.0, "duration": 3.0}
C = {"type": "COMMENTARY", "at": 2.0, "offset": 0.3, "duration": 2.4, "audio": "commentary/c1.wav", "script": "Hold on..."}
S = {"type": "SOUND_EFFECT", "at": 2.0, "intent": "impact"}


def tl(*events):
    return Timeline.model_validate({"version": 1, "events": list(events)})


def test_valid_timeline_and_accessors():
    t = tl(P, S, C)
    (pause,) = t.pauses
    assert t.commentary_for(pause)[0].audio == "commentary/c1.wav"
    assert t.sound_effects_for(pause)[0].intent.value == "impact"


def test_empty_timeline_is_valid():
    assert tl().pauses == ()


def test_out_of_order_events_rejected():
    with pytest.raises(ValidationError, match="out of order"):
        tl({**P, "at": 5.0}, {**P, "at": 2.0})


def test_duplicate_pause_rejected():
    with pytest.raises(ValidationError, match="same time"):
        tl(P, dict(P))


def test_commentary_needs_a_pause():
    with pytest.raises(ValidationError, match="no PAUSE_SOURCE"):
        tl(C)


def test_commentary_must_fit_inside_pause():
    with pytest.raises(ValidationError, match="pause is only"):
        tl({**P, "duration": 2.0}, C)


def test_commentary_overlap_rejected():
    c2 = {**C, "offset": 1.0, "duration": 1.0, "audio": "commentary/c2.wav"}
    with pytest.raises(ValidationError, match="overlaps"):
        tl(P, C, c2)


def test_sequential_commentary_in_one_pause_is_fine():
    c2 = {**C, "offset": 2.7, "duration": 0.3, "audio": "commentary/c2.wav"}
    tl(P, C, c2)


@pytest.mark.parametrize("bad", ["/etc/passwd", "../x.wav", "a/../../b.wav", "C:\\x.wav", "\\\\server\\share\\x.wav", "", "."])
def test_unsafe_audio_paths_rejected(bad):
    with pytest.raises(ValidationError, match="unsafe audio path|path"):
        tl(P, {**C, "audio": bad})


@pytest.mark.parametrize("given, expected", [("commentary\\c1.wav", "commentary/c1.wav"), ("./c1.wav", "c1.wav"), ("a//b.wav", "a/b.wav")])
def test_harmless_path_forms_are_normalised(given, expected):
    t = tl(P, {**C, "audio": given})
    assert t.commentary_for(t.pauses[0])[0].audio == expected


@pytest.mark.parametrize("bad", [
    {"type": "RUN_SHELL", "cmd": "rm -rf /"},          # unknown event types can't smuggle anything in
    {**P, "extra": 1},                                  # unknown fields rejected
    {**P, "duration": 0}, {**P, "duration": -1}, {**P, "at": -0.1},
    {**S, "intent": "boom"},
])
def test_garbage_rejected(bad):
    with pytest.raises(ValidationError):
        tl(bad)


def test_load_timeline_gives_readable_errors(tmp_path):
    f = tmp_path / "t.json"
    f.write_text('{"events": [{"type": "PAUSE_SOURCE", "at": 1, "duration": -3}]}', encoding="utf-8")
    with pytest.raises(TimelineError, match="events.0.PAUSE_SOURCE.duration"):
        load_timeline(f)
    with pytest.raises(TimelineError, match="cannot read"):
        load_timeline(tmp_path / "missing.json")
    f.write_text("not json", encoding="utf-8")
    with pytest.raises(TimelineError):
        load_timeline(f)


def test_hash_is_stable_and_sensitive(tmp_path):
    assert tl(P, C).content_hash() == tl(P, C).content_hash()
    assert tl(P, C).content_hash() != tl({**P, "duration": 3.5}, C).content_hash()


def test_json_round_trip(tmp_path):
    t = tl(P, S, C)
    f = tmp_path / "t.json"
    f.write_text(t.model_dump_json(indent=2), encoding="utf-8")
    assert load_timeline(f) == t
