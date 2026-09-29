"""The full analyze -> generate -> render pipeline with fake AI providers and REAL ffmpeg.

Source: 30 s, red 0-10 s, green 10-20 s, blue 20-30 s, with a 440 Hz tone. Fake speech (times in source seconds):
  arg_0000 (chunk_0000)  2.0-5.6   "Rust is always faster than C ..."      -> a thought ranked 9.0 (selected)
  arg_0001 (chunk_0001)  12.0-15.6 "Memory safety therefore costs ..."      -> a thought ranked 7.3 (selected)
  arg_0002 (chunk_0002)  22.0-25.2 "So everyone should rewrite ..."         -> a thought ranked 2.0 (below the floor: rejected)

There is no commentary-duration ceiling and no cap on comments per argument: every thought that clears the single
quality floor is used unless it collides in time with a stronger one (in which case it becomes a reserve fallback).
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from commentary.app import pipeline, services
from commentary.app.debug_report import build_report
from commentary.domain.analysis import ArgumentsFile
from commentary.domain.commentary import CommentaryFile, SelectionFile
from commentary.domain.timeline import load_timeline
from commentary.errors import ProjectError, ProviderError
from commentary.media.probe import probe_audio

from conftest import make_config
from fakes import FakeTTS, FakeTranscriber, ScriptedLLM, ang, make_transcript, providers
from helpers import dominant_colour, dominant_freq, make_rgb_source, pixel_at_frame, read_audio, write_tone

pytestmark = pytest.mark.media

TRANSCRIPT = make_transcript([
    (2.0, "Rust is always faster than C in every benchmark."),
    (12.0, "Memory safety therefore costs absolutely nothing at runtime today."),
    (22.0, "So everyone should rewrite everything immediately this year."),
], duration=30.0)
ANGLE_RUST = "Speed depends on the workload and compiler flags far more than on the language itself"
ANGLE_MEM = "Bounds checks and similar safety checks do cost some runtime, though usually very little"
ANGLE_REWRITE = "A rewrite throws away years of quiet bug fixes that the old code already contains"
SEPARATE = [["chunk_0000"], ["chunk_0001"], ["chunk_0002"]]          # what the model says: three separate arguments
ANGLES = {
    "arg_0000": [ang(ANGLE_RUST, type="skeptical_challenge", value=9, novelty=9)],    # rank 9.0: selected
    "arg_0001": [ang(ANGLE_MEM, type="correction", value=8, novelty=6)],              # rank 7.3: selected
    "arg_0002": [ang(ANGLE_REWRITE, type="implication", value=2, novelty=2)],         # rank 2.0: below the default floor (3.0), rejected
}
SCRIPTS = {
    "Rust": "Hold on, always faster in every benchmark is a huge claim for Rust, because speed depends on the workload and the compiler flags used.",
    "Memory": "Careful, though: memory safety does cost something at runtime, because bounds checks add overhead, even if it is usually small.",
    "rewrite": "Rewrites are rarely free, because the costs hide in years of quiet bug fixes that the old code already contains, so everyone should think first.",
}
EXTRA = {"analysis": {"chunk_min_words": 4, "chunk_target_words": 6, "argument_min_words": 4}, "llm": {"max_retries": 1}}


def merged(extra):
    out = {k: dict(v) for k, v in EXTRA.items()}
    for k, v in (extra or {}).items():
        out.setdefault(k, {}).update(v)
    return out


@pytest.fixture(scope="session")
def source30(tmp_path_factory) -> Path:
    return make_rgb_source(tmp_path_factory.mktemp("s30") / "rgb30.mp4", seconds_each=10)


def rig(tmp_path, source, *, extra=None, angles=ANGLES, scripts=SCRIPTS, groups=SEPARATE, **llm_kw):
    cfg_extra = merged(extra)
    cfg = make_config(tmp_path, sfx=write_tone(tmp_path / "impact.wav", 1500, 0.2), extra=cfg_extra)
    ws = services.create_project(str(source), name="demo", config=cfg)
    stt, llm, tts = FakeTranscriber(TRANSCRIPT), ScriptedLLM(angles=angles, scripts=scripts, groups=groups, **llm_kw), FakeTTS()
    return SimpleNamespace(cfg=cfg, ws=ws, stt=stt, llm=llm, tts=tts, prov=providers(stt, llm, tts))


@pytest.fixture
def r(tmp_path, source30):
    return rig(tmp_path, source30)


def run_both(x, **kw):
    return pipeline.analyze_project(x.ws, x.cfg, x.prov, **kw), pipeline.generate_project(x.ws, x.cfg, x.prov, **kw)


# ------------------------------------------------------------------------------------------ the happy path
def test_a_reaction_video_comes_out_of_the_whole_pipeline(r, tmp_path):
    a, g = run_both(r)
    assert set(a.stages.values()) == {"ran"} and set(g.stages.values()) == {"ran"}
    assert a.chunks == 3 and a.arguments == 3 and a.angles == 3 and a.arguments_with_angles == 3
    assert a.understood_words > 0 and a.understanding_truncated is False

    # every stage left an inspectable artifact, INCLUDING the new global understanding pass
    for rel in ("transcript/transcript.json", "analysis/chunks.json", "analysis/understanding.json", "analysis/arguments.json",
                "analysis/angles.json", "commentary/selection.json", "commentary/commentary.json", "commentary/voiced.json",
                "timeline/timeline.json", "audio/audio_16k.wav"):
        assert (r.ws.root / rel).is_file(), rel

    # both thoughts above the floor were used; the one below the floor was rejected outright (no ceiling to blame it on)
    assert (g.selected, g.written, g.final) == (2, 2, 2)
    voiced = CommentaryFile.model_validate_json((r.ws.root / "commentary" / "voiced.json").read_text())
    assert [i.chunk_id for i in voiced.items] == ["chunk_0000", "chunk_0001"]
    assert all(a.quality.passed and a.quality.checked_by == "rules+model" for a in voiced.attempts if a.outcome == "accepted")
    selection = SelectionFile.model_validate_json((r.ws.root / "commentary" / "selection.json").read_text())
    weak = next(d for d in selection.decisions if d.cluster_id == "arg_0002")
    assert weak.status == "rejected" and weak.rule == "floor.min_rank_score=3" and "below the floor" in weak.reason
    assert len(r.tts.texts) == 2 and r.llm.calls["write"] == 2 and r.llm.calls["judge"] == 2 and r.llm.calls["angles"] == 3
    assert r.llm.calls["understanding"] == 1                       # ONE pass over the whole video, not one per chunk/argument

    # the timeline pauses sit in the silence right after the speech, and durations come from the measured audio
    tl = load_timeline(r.ws.timeline_path)
    p1, p2 = tl.pauses
    assert 5.6 < p1.at < 12.0 and 15.6 < p2.at < 22.0
    for pause in tl.pauses:
        (com,) = tl.commentary_for(pause)
        assert com.duration == pytest.approx(probe_audio(r.ws.root / com.audio).duration, abs=0.002)
        assert [e.intent.value for e in tl.sound_effects_for(pause)] == ["impact"]

    # ...and the M1 renderer turns it into a real video
    res = services.render_project(r.ws, r.cfg, profile_name="t169")
    assert all(c.passed for c in res.checks), [c for c in res.checks if not c.passed]
    freezes = [s for s in res.plan.video if s.kind == "freeze"]
    assert res.plan.total_frames == 900 + sum(s.frames for s in freezes)
    mid = lambda s: s.out_start_frame + s.frames // 2
    assert dominant_colour(pixel_at_frame(res.output, mid(freezes[0]))) == "red"
    assert dominant_colour(pixel_at_frame(res.output, mid(freezes[1]))) == "green"

    sr, audio = read_audio(res.output, tmp_path)
    t0 = p1.at
    assert abs(dominant_freq(audio, sr, t0 - 1.5, t0 - 0.2) - 440) < 15              # the source was playing
    assert abs(dominant_freq(audio, sr, t0 + 0.03, t0 + 0.17) - 1500) < 40            # impact sound at the interruption
    assert abs(dominant_freq(audio, sr, t0 + 1.0, t0 + 3.0) - 700) < 25               # commentary voice (fake TTS tone)


def test_the_prompts_ask_for_thinking_not_narration_and_reference_the_global_understanding(r):
    run_both(r)
    everything = " ".join(m["content"] for p in r.llm.prompts for m in p)
    understanding_prompt = next(p for p in r.llm.prompts if "overall_topic" in p[0]["content"])[0]["content"]
    assert "Before reacting to any single moment" in understanding_prompt
    angles = next(p for p in r.llm.prompts if "stress-test" in p[0]["content"])[0]["content"]
    assert "not sentence by sentence" in angles and "what can I add here that the speaker did not already give" in angles
    assert "already watched this whole video once" in angles                      # the global understanding is threaded in
    write = next(p for p in r.llm.prompts if "You just paused the video" in p[0]["content"])[0]["content"]
    assert "thinking aloud" in write and "Do NOT summarise" in write and "on the topic's own terms" in write
    assert "default answer is NO" not in everything and "choose NO INTERRUPTION" not in everything      # the gatekeeper wording is gone
    assert "% of the source" not in everything and "ceiling" not in everything.lower()                  # no duration-percentage framing anywhere


def test_a_custom_persona_replaces_the_default(tmp_path, source30):
    x = rig(tmp_path, source30, extra={"commentary": {"persona": "You are a dry-witted historian."}})
    run_both(x)
    assert any("dry-witted historian" in p[0]["content"] and "stress-test" in p[0]["content"] for p in x.llm.prompts)
    assert any("dry-witted historian" in p[0]["content"] and "You just paused the video" in p[0]["content"] for p in x.llm.prompts)
    assert not any("technically knowledgeable person" in p[0]["content"] for p in x.llm.prompts)


# ------------------------------------------------------------------------------------------ caching / resume
def test_running_everything_twice_costs_nothing_the_second_time(r):
    run_both(r)
    counts = (r.stt.calls, dict(r.llm.calls), list(r.tts.texts))
    a, g = run_both(r)
    assert set(a.stages.values()) == {"cached"} and set(g.stages.values()) == {"cached"}
    assert (r.stt.calls, dict(r.llm.calls), r.tts.texts) == counts


def test_swapping_the_model_recomputes_only_what_the_model_touches(r):
    run_both(r)
    before = dict(r.llm.calls)
    r.llm.fingerprint = "fake-llm:bigger-model"
    a, g = run_both(r)
    assert a.stages["extract_audio"] == a.stages["transcribe"] == a.stages["chunk"] == "cached"
    assert a.stages["understanding"] == a.stages["arguments"] == a.stages["angles"] == "ran"
    assert r.llm.calls["arguments"] > before["arguments"] and r.llm.calls["angles"] > before["angles"]
    assert r.llm.calls["understanding"] > before["understanding"]


def test_tightening_the_floor_reuses_cached_model_answers(r):
    run_both(r)
    writes, judged, spoken = r.llm.calls["write"], r.llm.calls["judge"], list(r.tts.texts)
    r.cfg.commentary.min_rank_score = 8.0                                             # only arg_0000 (rank 9.0) now clears the floor
    a, g = run_both(r)
    assert a.stages["angles"] == "cached" and g.stages["select"] == "ran"
    assert (g.selected, g.final) == (1, 1)
    assert (r.llm.calls["write"], r.llm.calls["judge"], r.tts.texts) == (writes, judged, spoken)         # no new model work at all
    assert len(load_timeline(r.ws.timeline_path).pauses) == 1
    assert len(list((r.ws.root / "commentary").glob("commentary_*.wav"))) == 1        # the unused voice file was cleaned up


def test_a_crash_midway_resumes_from_the_last_finished_window(tmp_path, source30):
    x = rig(tmp_path, source30, extra={"analysis": {"argument_window_chunks": 2}}, crash_on=("arguments", 2))
    with pytest.raises(RuntimeError, match="simulated crash"):
        pipeline.analyze_project(x.ws, x.cfg, x.prov)
    stages = {st["stage"] if "stage" in st else st["name"]: st["status"] for st in services.project_status(x.ws)["stages"]}
    assert stages["arguments"] == "failed" and stages["chunk"] == "done"
    assert x.llm.closed                                                              # the model was released even on a crash

    healthy = ScriptedLLM(angles=ANGLES, scripts=SCRIPTS, groups=SEPARATE)
    a = pipeline.analyze_project(x.ws, x.cfg, providers(x.stt, healthy, x.tts))
    assert a.stages["transcribe"] == "cached" and a.stages["arguments"] == "ran"
    assert healthy.calls["arguments"] == 1                                           # window 1 was already saved


# ------------------------------------------------------------------------------------------ bad model output
def test_malformed_json_is_retried_and_the_pipeline_carries_on(tmp_path, source30):
    x = rig(tmp_path, source30, garbage=lambda kind, n: kind == "arguments" and n == 1)
    a = pipeline.analyze_project(x.ws, x.cfg, x.prov)
    assert x.llm.calls["arguments"] == 2 and a.failed_arguments == 0
    assert not (x.ws.root / "logs" / "llm_failures").exists()


def test_one_hopeless_window_is_recorded_and_the_video_is_still_analysed(tmp_path, source30):
    x = rig(tmp_path, source30, extra={"analysis": {"argument_window_chunks": 2}}, garbage=lambda kind, n: kind == "arguments" and n in (2, 3))
    a = pipeline.analyze_project(x.ws, x.cfg, x.prov)
    assert a.failed_arguments == 1 and a.arguments == 3 and a.angles == 3                # the bad window became one argument; later stages ran
    failure = json.loads((x.ws.root / "logs" / "llm_failures" / "arguments_w002.json").read_text())
    assert len(failure["attempts"]) == 2 and "not json" in failure["attempts"][0]["raw"]
    assert any("unusable" in r for r in ArgumentsFile.model_validate_json((x.ws.root / "analysis" / "arguments.json").read_text()).repairs)


def test_a_model_that_never_answers_validly_is_a_clear_error_not_a_crash(tmp_path, source30):
    x = rig(tmp_path, source30, garbage=lambda kind, n: True)
    with pytest.raises(ProjectError, match="no valid grouping"):
        pipeline.analyze_project(x.ws, x.cfg, x.prov)


# ------------------------------------------------------------------------------------------ silence is a valid outcome, but a high bar
def test_when_the_model_has_nothing_worth_adding_the_result_is_a_clean_zero(tmp_path, source30):
    x = rig(tmp_path, source30, angles={})
    a, g = run_both(x)
    assert a.angles == 0 and g.final == 0
    assert x.llm.calls["write"] == 0 and x.tts.texts == []
    assert load_timeline(x.ws.timeline_path).events == ()
    res = services.render_project(x.ws, x.cfg, profile_name="t169")
    assert res.plan.total_frames == 900 and all(c.passed for c in res.checks)          # the source, untouched


# ------------------------------------------------------------------------------------------ quality gate
def test_a_narrator_style_draft_is_sent_back_with_the_reason_then_accepted(tmp_path, source30):
    def writer(messages):
        if any("Rejected by the editor" in m["content"] for m in messages):
            return {"skip": False, "script": SCRIPTS["Rust"], "value_added": "It asks what was actually measured."}
        return {"skip": False, "script": "That's a bold claim. We need more evidence before we can say Rust is faster in every benchmark.",
                "value_added": "Doubts it."}
    x = rig(tmp_path, source30, angles={"arg_0000": ANGLES["arg_0000"]}, writer=writer)
    _, g = run_both(x)
    assert x.llm.calls["write"] == 2 and g.final == 1
    tl = load_timeline(x.ws.timeline_path)
    assert tl.commentary_for(tl.pauses[0])[0].script == SCRIPTS["Rust"]


def test_commentary_that_keeps_failing_the_quality_check_is_dropped_with_its_reason(tmp_path, source30):
    bad = {"skip": False, "script": "That's a bold claim. We need more evidence before we can say Rust is faster in every benchmark.", "value_added": "Doubts it."}
    x = rig(tmp_path, source30, angles={"arg_0000": ANGLES["arg_0000"]}, writer=lambda m: bad)
    _, g = run_both(x)
    assert g.final == 0 and x.tts.texts == [] and x.llm.calls["write"] == 3           # first draft + two rewrites, then it gives up
    assert any(s.stage == "quality" and "bold claim" in s.reason for s in g.skipped)


def test_the_model_may_decline_to_speak(tmp_path, source30):
    x = rig(tmp_path, source30, angles={"arg_0000": ANGLES["arg_0000"]}, writer=lambda m: {"skip": True, "script": "", "value_added": ""})
    _, g = run_both(x)
    assert g.final == 0 and any("nothing to say" in s.reason for s in g.skipped)


# ------------------------------------------------------------------------------------------ reserve fallback: a genuine attempt, not a ceiling workaround
def test_a_spacing_collision_produces_a_reserve_not_a_rejection(tmp_path, source30):
    """Two thoughts about the SAME moment: the stronger one is selected, the other is a fallback for that exact spot -
    not thrown away, because it lost to a rival, not because it was weak."""
    close = {"arg_0000": [ang(ANGLE_RUST, type="skeptical_challenge", value=9, novelty=9),
                          ang("A second, still-solid point about the very same claim regarding Rust's speed", type="agreement_with_reason", value=6, novelty=6)]}
    x = rig(tmp_path, source30, angles=close)
    _, g = run_both(x)
    sel = SelectionFile.model_validate_json((x.ws.root / "commentary" / "selection.json").read_text())
    assert len(sel.selected) == 1 and sel.selected[0].rank_score == 9.0
    assert len(sel.reserve) == 1 and sel.reserve[0].rank_score == 6.0
    assert next(d for d in sel.decisions if d.status == "reserve").rule == "spacing.min_gap_seconds=3"


def test_when_a_selected_thought_cannot_be_written_the_reserve_for_that_spot_is_tried(tmp_path, source30):
    reserve_angle = "A second, still-solid point about the very same claim regarding Rust's speed"
    close = {"arg_0000": [ang(ANGLE_RUST, type="skeptical_challenge", value=9, novelty=9),
                          ang(reserve_angle, type="agreement_with_reason", value=6, novelty=6)]}
    reserve_script = "Yeah, actually, the workload matters more than people give it credit for when comparing these languages."

    def writer(messages):
        heard = next(m["content"] for m in messages if m["role"] == "user")
        if "second, still-solid point" in heard or reserve_angle in "".join(m["content"] for m in messages):
            return {"skip": False, "script": reserve_script, "value_added": "Adds the missing nuance."}
        return {"skip": True, "script": "", "value_added": ""}     # the stronger pick's own draft never lands

    x = rig(tmp_path, source30, angles=close, writer=writer)
    _, g = run_both(x)
    assert g.selected == 1 and g.final == 1
    voiced = CommentaryFile.model_validate_json((x.ws.root / "commentary" / "voiced.json").read_text())
    assert voiced.items[0].script == reserve_script
    assert any(a.kind == "reserve" and a.outcome.startswith("accepted") for a in voiced.attempts)


# ------------------------------------------------------------------------------------------ voice, and NO duration ceiling
def test_a_tts_failure_names_the_line_and_the_next_run_resumes(r):
    pipeline.analyze_project(r.ws, r.cfg, r.prov)
    r.tts.fail_on = 2
    with pytest.raises(ProviderError, match=r"commentary_002 \(chunk chunk_0001"):
        pipeline.generate_project(r.ws, r.cfg, r.prov)
    assert r.tts.closed and len(r.tts.texts) == 1
    healthy = FakeTTS()
    g = pipeline.generate_project(r.ws, r.cfg, providers(r.stt, r.llm, healthy))
    assert g.final == 2 and len(healthy.texts) == 1                                    # only the missing line was voiced


def test_there_is_no_duration_ceiling_even_when_the_measured_audio_is_long(r):
    """A regression guard for the removed budget: two long, well-spaced thoughts are BOTH kept, however long they measure."""
    pipeline.analyze_project(r.ws, r.cfg, r.prov)
    long_tts = FakeTTS(seconds_per_line=14.0)             # under the old 70%-of-30s ceiling this pair would have exceeded it
    g = pipeline.generate_project(r.ws, r.cfg, providers(r.stt, r.llm, long_tts))
    assert (g.written, g.final) == (2, 2)
    assert g.stats.final_seconds == pytest.approx(28.0)   # sum of measured commentary audio itself, no ceiling to check it against
    assert not any(s.stage == "budget" for s in g.skipped)          # that stage/reason no longer exists at all


def test_the_timeline_uses_the_measured_length_not_the_estimate(r):
    pipeline.analyze_project(r.ws, r.cfg, r.prov)
    pipeline.generate_project(r.ws, r.cfg, providers(r.stt, r.llm, FakeTTS(seconds_per_line=5.0)))
    tl = load_timeline(r.ws.timeline_path)
    assert [c.duration for c in tl.events if hasattr(c, "script")] == [5.0, 5.0]        # the estimate would have been ~9-10 s


# ------------------------------------------------------------------------------------------ CLI
def test_cli_plans_the_analysis_and_explains_missing_steps(r, monkeypatch):
    from click.testing import CliRunner
    from commentary.cli import cli

    cfgfile = r.ws.root.parent / "c.yaml"
    cfgfile.write_text(f"project: {{output_directory: {r.ws.root.parent}}}\nanalysis: {{chunk_min_words: 4, chunk_target_words: 6, argument_min_words: 4}}\n", encoding="utf-8")
    monkeypatch.setattr(pipeline, "default_providers", lambda config: r.prov)
    run = CliRunner()
    out = run.invoke(cli, ["--config", str(cfgfile), "generate", "demo"])
    assert out.exit_code == 2 and "commentary analyze" in out.output
    out = run.invoke(cli, ["--config", str(cfgfile), "analyze", "demo", "--chunks-only"])
    assert out.exit_code == 0 and "3 chunks -> 1 argument-grouping call(s), then one stress-test call per argument" in out.output
    assert sum(r.llm.calls.values()) == 0                                               # planning used no LLM at all
    out = run.invoke(cli, ["--config", str(cfgfile), "analyze", "demo"])
    assert out.exit_code == 0 and "understood the video" in out.output
    assert "analysed 3 chunks as 3 argument(s); the model found 3 thought(s)" in out.output


# ------------------------------------------------------------------------------------------ 8 GB rule
def test_only_one_model_is_alive_at_a_time(tmp_path, source30):
    x = rig(tmp_path, source30)

    class GuardedLLM(ScriptedLLM):
        def generate(self, *a, **k):
            assert x.stt.closed, "Whisper must be released before the LLM works"
            return super().generate(*a, **k)

    class GuardedTTS(FakeTTS):
        def synthesize(self, *a, **k):
            assert x.llm.closed, "the LLM must be released before the TTS model works"
            return super().synthesize(*a, **k)

    x.llm = GuardedLLM(angles=ANGLES, scripts=SCRIPTS, groups=SEPARATE)
    x.tts = GuardedTTS()
    x.prov = providers(x.stt, x.llm, x.tts)
    _, g = run_both(x)
    assert g.final == 2 and x.stt.closed and x.llm.closed and x.tts.closed


# ------------------------------------------------------------------------------------------ what the logs and the debug report show
def test_a_video_can_get_more_comments_than_arguments_when_they_all_earn_it(tmp_path, source30, log_lines):
    """Regression guard for the removed per-argument cap and the removed short-video special case: any number of
    well-spaced thoughts above the floor are used, on a short video exactly like on a long one."""
    generous = {"arg_0000": [ang(ANGLE_RUST, type="skeptical_challenge", value=6, novelty=6)],
               "arg_0001": [ang(ANGLE_MEM, type="correction", value=6, novelty=6)],
               "arg_0002": [ang(ANGLE_REWRITE, type="implication", value=6, novelty=6)]}
    x = rig(tmp_path, source30, angles=generous)
    _, g = run_both(x)
    assert g.selected == 3 and g.final == 3 and len(load_timeline(x.ws.timeline_path).pauses) == 3
    assert any("SELECTED arg_0002" in line for line in log_lines)


def test_the_logs_show_every_step_and_every_reason(r, log_lines):
    run_both(r)
    text = "\n".join(log_lines)
    assert "[TRANSCRIBE] transcript: 3 segment(s), 26 word(s)" in text and "low-confidence" in text
    assert "[CHUNK] 3 chunk(s) from 26 words" in text
    assert "[UNDERSTANDING] topic:" in text and "[UNDERSTANDING] thesis:" in text
    assert "[ARGUMENTS] arg_0000" in text and "claim: The speaker makes one escalating argument." in text
    assert "[ANGLES] arg_0000 notes: first reaction:" in text and "expert:" in text and "thought 1 [skeptical_challenge/" in text
    assert "[ANGLES] 3 angle(s) across 3 of 3 argument(s)" in text
    assert "[SELECTION]   SELECTED arg_0000" in text and "[SELECTION]   REJECTED arg_0002" in text
    assert "rule: floor.min_rank_score=3" in text
    assert "[SELECTION] result: 2 selected, 0 in reserve, 1 rejected" in text
    assert "[COMMENTARY] write 1/2 arg_0000/skeptical_challenge try 1: ACCEPTED (score 8" in text
    assert "[SUMMARY] drafts: 2 written, 2 accepted, 0 accepted with warnings, 0 rejected" in text


def test_nothing_selected_says_why(tmp_path, source30, log_lines):
    x = rig(tmp_path, source30, angles={"arg_0000": [ang(ANGLE_RUST, value=1, novelty=1)]})
    run_both(x)
    text = "\n".join(log_lines)
    assert "REJECTED" in text and "below the floor" in text and "nothing was selected: every thought was rejected" in text


def test_the_debug_report_tells_the_whole_story(r):
    assert "(not created yet: run `commentary analyze`)" in "\n".join(build_report(r.ws))
    run_both(r)
    text = "\n".join(build_report(r.ws))
    for header in ("1. TRANSCRIPT", "2. GLOBAL UNDERSTANDING", "3. CHUNKS", "4. ARGUMENTS", "ARGUMENT/CONTEXT", "STRESS TEST",
                   "POSSIBLE COMMENTARY ANGLES", "SELECTED ANGLE", "GENERATED COMMENTARY", "QUALITY CHECK", "5. SUMMARY"):
        assert header in text, header
    assert "Rust is always faster than C" in text and ANGLE_RUST in text and "interruption justified: yes" in text
    assert "no duration ceiling and no per-argument cap" in text


def test_cli_debug_command(r, monkeypatch):
    from click.testing import CliRunner
    from commentary.cli import cli

    run_both(r)
    cfgfile = r.ws.root.parent / "c.yaml"
    cfgfile.write_text(f"project: {{output_directory: {r.ws.root.parent}}}\n", encoding="utf-8")
    out = CliRunner().invoke(cli, ["--config", str(cfgfile), "debug", "demo"])
    assert out.exit_code == 0 and "ARGUMENT/CONTEXT" in out.output and "QUALITY CHECK" in out.output and "GLOBAL UNDERSTANDING" in out.output
