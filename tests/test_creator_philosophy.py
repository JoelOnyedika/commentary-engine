"""The commentator is a co-host for ANY topic, the interruption is the product, and nothing is discarded silently.

Covers: reactions on non-software topics (and software only when it earns its place), several comments per argument,
'mediocre beats nothing' (soft weaknesses are used, hard failures are not), and complete visibility into every rejection.
"""
from pathlib import Path

import pytest

from commentary.app.debug_report import build_report, rejection_summary
from commentary.app.evaluate import evaluate_transcript, load_transcript
from commentary.config import AppConfig
from commentary.domain.analysis import ArgumentsFile
from commentary.domain.commentary import CommentaryFile, SelectionFile
from commentary.intelligence import prompts

from fakes import ScriptedLLM, ang, providers

FIX = Path(__file__).parent / "fixtures"
CLAIM = "AI will soon beat nearly every human at software engineering"
ANALOGY_ANGLE = "The chess comparison hides that a chess engine plays a game whose rules are handed to it, while engineering starts by deciding what to build"
BETTER_ANGLE = "Better at what, exactly: passing tests is different from deciding what to build and keeping it working for years"
FIRST = ("Okay, but what does better even mean here? Writing code that passes tests is one thing, while deciding what to build and keeping it "
         "working for years is a very different job.")
SECOND = ("Okay, but the Stockfish comparison breaks down here. Chess hands you the rules and the goal. Software engineering starts earlier, "
          "with deciding what problem is worth solving in the first place.")


def run(tmp_path, fixture="elon_stockfish.txt", config=None, **kw):
    llm = ScriptedLLM(claim=kw.pop("claim", CLAIM), **kw)
    where = evaluate_transcript(load_transcript(FIX / fixture), config or AppConfig(), providers(None, llm, None), tmp_path / "eval")
    return llm, where


def written(where):
    return CommentaryFile.model_validate_json((where / "commentary" / "commentary.json").read_text())


def by_heard(first, second):
    """A writer that answers according to how much of the clip has been heard at the pause."""
    def write(messages):
        user = messages[1]["content"]
        text = second if "stockfish level" in user else first
        return {"skip": False, "script": text, "value_added": "It adds the missing point."}
    return write


# ------------------------------------------------------------------------------------------ several comments from one argument
def test_one_argument_can_yield_several_comments_that_follow_it(tmp_path):
    angles = {"arg_0000": [ang(BETTER_ANGLE, type="hidden_assumption", after_chunk="chunk_0000", value=8),
                           ang(ANALOGY_ANGLE, type="distinction", after_chunk="chunk_0003", value=8, novelty=8)]}
    llm, where = run(tmp_path, angles=angles, writer=by_heard(FIRST, SECOND))
    args = ArgumentsFile.model_validate_json((where / "analysis" / "arguments.json").read_text())
    assert len(args.clusters) == 1                                                            # still ONE argument...
    items = written(where).items
    assert [i.chunk_id for i in items] == ["chunk_0000", "chunk_0003"] and [i.cluster_id for i in items] == ["arg_0000", "arg_0000"]   # ...two comments
    assert items[0].source_timestamp < 15 < items[1].source_timestamp                         # one early, one at the end


# ------------------------------------------------------------------------------------------ any topic
@pytest.mark.parametrize("fixture", ["biology_detox.txt", "brain_computation.txt", "hacking_file.txt", "history_rome.txt",
                                     "economics_money.txt", "space_sound.txt"])
def test_every_topic_goes_through_the_same_process_and_is_reacted_to_on_its_own_terms(tmp_path, fixture):
    llm, where = run(tmp_path, fixture, claim="A popular claim that is not quite right",
                     angles={"arg_0000": [ang("The claim skips over an important exception that changes how it should be understood", type="missing_context", value=7)]},
                     writer=lambda m: {"skip": False, "script": "Hold on, that skips an important exception, because the claim only holds in the simple case and breaks as soon as conditions change.",
                                       "value_added": "It names the exception."})
    assert len(written(where).items) == 1
    for prompt in llm.prompts:
        system = prompt[0]["content"].lower()
        assert "python" not in system and "javascript" not in system and "database" not in system   # no software examples to copy
    persona = next(p for p in llm.prompts if "co-host" in p[0]["content"])[0]["content"]
    assert "ANY topic" in persona and "biology" in persona and "history" in persona and "economics" in persona
    assert "on its own terms" in persona or "own terms" in persona


def test_the_persona_makes_engineering_a_habit_of_mind_not_a_topic():
    persona = prompts.DEFAULT_PERSONA
    for habit in ("what the evidence is", "what is being assumed", "alternative explanations", "push back on", "tradeoffs"):
        assert habit in persona
    assert "never as your opening move" in persona and "neither agree automatically nor disagree automatically" in persona


def test_software_dragged_into_a_biology_video_is_rejected_and_rewritten(tmp_path):
    def writer(messages):
        rewritten = any("Rejected by the editor" in m["content"] for m in messages)
        text = ("Hold on, that's only half true. Your liver and kidneys do the heavy lifting, but a detox tea can't speed them up, because "
                "nothing limits them except how much you take in.") if rewritten else \
               "Okay, so this is basically like a Python garbage collector, your liver just runs cleanup jobs all day without anyone asking it to."
        return {"skip": False, "script": text, "value_added": "It corrects the detox idea."}
    _, where = run(tmp_path, "biology_detox.txt", claim="Detox products help the body remove toxins",
                   angles={"arg_0000": [ang("A detox tea cannot speed up organs that are already working as fast as they are able to", type="correction", value=8)]},
                   writer=writer)
    attempts = written(where).attempts
    assert [a.outcome for a in attempts] == ["rejected", "accepted"]
    assert "forced_expertise" in [f.id for f in attempts[0].quality.failures] and "software reference" in attempts[0].reason
    assert "Python" not in written(where).items[0].script


# ------------------------------------------------------------------------------------------ mediocre beats nothing; hard failures still do not get through
WEAK = "Honestly it depends on a lot of factors that nobody has really measured properly yet, so I would not read too much into it."


def test_a_draft_with_only_soft_weaknesses_is_used_and_marked(tmp_path, log_lines):
    _, where = run(tmp_path, angles={"arg_0000": [ang(ANALOGY_ANGLE, type="analogy_check")]},
                   writer=lambda m: {"skip": False, "script": WEAK, "value_added": "Says it depends."})
    w = written(where)
    assert len(w.items) == 1 and w.attempts[0].outcome == "accepted_with_warnings" and w.attempts[0].quality.verdict == "warn"
    assert {f.severity for f in w.attempts[0].quality.failures} == {"soft"}
    text = "\n".join(log_lines)
    assert "ACCEPTED WITH WARNINGS" in text and "weaknesses:" in text
    assert "USED WITH WARNINGS" in "\n".join(build_report(where))


def test_strict_mode_turns_the_same_warnings_back_into_rejections(tmp_path):
    cfg = AppConfig.model_validate({"commentary": {"accept_with_warnings": False}})
    _, where = run(tmp_path, config=cfg, angles={"arg_0000": [ang(ANALOGY_ANGLE, type="analogy_check")]},
                   writer=lambda m: {"skip": False, "script": WEAK, "value_added": "Says it depends."})
    assert written(where).items == [] and all(a.outcome == "rejected" for a in written(where).attempts)


def test_hard_failures_are_never_used_even_though_mediocre_beats_nothing(tmp_path):
    bold = "That's a bold claim. We need more evidence before we can say software engineers are being outperformed by AI."
    _, where = run(tmp_path, angles={"arg_0000": [ang(ANALOGY_ANGLE, type="analogy_check")]},
                   writer=lambda m: {"skip": False, "script": bold, "value_added": "Doubts it."})
    assert written(where).items == [] and {f.severity for a in written(where).attempts for f in a.quality.failures} >= {"hard"}


# ------------------------------------------------------------------------------------------ visibility: nothing is discarded silently
def test_every_rejected_angle_is_logged_with_claim_score_rule_and_reason(tmp_path, log_lines):
    generic = "The claim is likely an overstatement and needs more evidence to be believed"
    run(tmp_path, angles={"arg_0000": [ang(generic, value=9, novelty=8)]})
    text = "\n".join(log_lines)
    assert "[SELECTION]   REJECTED arg_0000  skeptical_challenge" in text and "score  8.7" in text and "rule: angle.generic_phrase" in text
    assert "reason: the thought itself is generic narration" in text
    assert f'claim: "{CLAIM}"' in text and f'angle: "{generic}"' in text


def test_every_rejected_draft_is_logged_with_its_text_the_failed_rule_and_a_confidence(tmp_path, log_lines):
    bold = "That's a bold claim. We need more evidence before we can say software engineers are being outperformed by AI."
    run(tmp_path, angles={"arg_0000": [ang(ANALOGY_ANGLE, type="analogy_check")]}, writer=lambda m: {"skip": False, "script": bold, "value_added": "Doubts it."})
    text = "\n".join(log_lines)
    assert "REJECTED | failed rule(s): generic_narration (hard)" in text
    assert "score 4 (confidence 40%)" in text or "(confidence" in text
    assert 'draft: "That\'s a bold claim. We need more evidence' in text and "why: uses narrator phrases" in text


def test_the_run_ends_with_a_count_of_why_content_was_discarded(tmp_path, log_lines):
    bold = "That's a bold claim. We need more evidence before we can say software engineers are being outperformed by AI."
    _, where = run(tmp_path, angles={"arg_0000": [ang(ANALOGY_ANGLE, type="analogy_check"),
                                                   ang("The claim is likely an overstatement and needs more evidence to be believed", type="skeptical_challenge")]},
                   writer=lambda m: {"skip": False, "script": bold, "value_added": "Doubts it."})
    sel = SelectionFile.model_validate_json((where / "commentary" / "selection.json").read_text())
    lines = rejection_summary(sel, written(where))
    assert any("rejected 1 x angle.generic_phrase" in line for line in lines)
    assert any("rejected drafts broke" in line and "generic_narration (hard)" in line for line in lines)
    report = "\n".join(build_report(where))
    assert "=== 6. WHY CONTENT WAS DISCARDED ===" in report and "generic_narration (hard)" in report


# ------------------------------------------------------------------------------------------ the fixtures themselves
@pytest.mark.parametrize("fixture", sorted(p.name for p in FIX.glob("*.txt")))
def test_every_fixture_is_a_transcript_the_pipeline_can_read(fixture):
    from commentary.intelligence.chunking import chunk_transcript
    tr = load_transcript(FIX / fixture)
    cf = chunk_transcript(tr, AppConfig().analysis, media_duration=tr.duration)
    assert tr.word_count >= 25 and len(cf.chunks) >= 1
