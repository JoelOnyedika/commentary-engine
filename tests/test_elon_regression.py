"""Regression: the Elon Musk / Stockfish clip that exposed the narrator behaviour.

The clip is ONE escalating argument (90% -> 99% -> no way to compete -> "Stockfish level"). Before the fix the system:
  * reacted sentence by sentence,
  * said "That's a bold claim..." and "Stockfish is already one of the best chess engines...",
  * explained the reference instead of asking whether the comparison holds.

These tests use a scripted model, so they check the SYSTEM's reasoning characteristics (how much context the model sees, what
is rejected, what is kept, what is visible in the debug report), not the wording. Whether the real model has the thought is
checked with `commentary eval tests/fixtures/elon_stockfish.txt`.
"""
from pathlib import Path

import pytest

from commentary.app.debug_report import build_report
from commentary.app.evaluate import evaluate_transcript, load_transcript
from commentary.config import AppConfig
from commentary.domain.commentary import CommentaryFile, SelectionFile

from fakes import ScriptedLLM, ang, providers

FIXTURE = Path(__file__).parent / "fixtures" / "elon_stockfish.txt"

ANALOGY = ("The chess comparison hides that a chess engine plays a game whose rules and goal are handed to it, "
           "while engineering starts by deciding what is worth building")
WHY = "It tests whether the speaker's own analogy actually holds"
BOLD = ("That's a bold claim. It might be true for specific tasks, but let's see more evidence before we can say 90% of all "
        "software engineers are outperformed.")
DEFINE = "Stockfish is already one of the best chess engines out there, so reaching its level might not be as significant a milestone as suggested."
THOUGHT = ("Okay, but this is where the Stockfish comparison starts to break down. Stockfish is playing a game where the rules and the goal "
           "are already given. Software engineering starts earlier than that, with deciding what problem is worth solving in the first place.")
CLAIM = "AI will soon beat nearly every human at software engineering, the way Stockfish beats every human at chess"


def writer_sequence(*drafts):
    """The model's first draft, then its rewrite after each rejection."""
    def write(messages):
        rejections = sum("Rejected by the editor" in m["content"] for m in messages)
        text = drafts[min(rejections, len(drafts) - 1)]
        return {"skip": False, "script": text, "value_added": "It shows where the speaker's analogy stops working."}
    return write


def run(tmp_path, **kw):
    tr = load_transcript(FIXTURE)
    llm = ScriptedLLM(claim=CLAIM, analogy="software engineering is like chess against Stockfish",
                      angles=kw.pop("angles", {"arg_0000": [ang(ANALOGY, type="analogy_check", why=WHY, value=9, novelty=8)]}), **kw)
    where = evaluate_transcript(tr, AppConfig(), providers(None, llm, None), tmp_path / "eval")
    return llm, where


def load(where, model, name):
    return model.model_validate_json((where / "commentary" / name).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------ 1. understanding the source
def test_the_clip_is_one_escalating_argument_and_is_thought_about_as_a_whole(tmp_path):
    llm, where = run(tmp_path, writer=writer_sequence(THOUGHT))
    from commentary.domain.analysis import ArgumentsFile
    args = ArgumentsFile.model_validate_json((where / "analysis" / "arguments.json").read_text())
    assert len(args.clusters) == 1 and len(args.clusters[0].chunk_ids) == 4                     # not four opportunities
    assert llm.calls["angles"] == 1                                                              # ONE careful look, not one per sentence
    seen = next(p for p in llm.prompts if "stress-test" in p[0]["content"])[-1]["content"]
    for part in ("90% of humans", "99%", "no way to compete", "stockfish level", "chess program"):
        assert part in seen                                                                      # the whole argument, in one prompt


def test_even_if_the_model_splits_it_sentence_by_sentence_the_code_puts_the_thought_back_together(tmp_path):
    singles = [["chunk_0000"], ["chunk_0001"], ["chunk_0002"], ["chunk_0003"]]
    llm, where = run(tmp_path, groups=singles, writer=writer_sequence(THOUGHT))
    from commentary.domain.analysis import ArgumentsFile
    args = ArgumentsFile.model_validate_json((where / "analysis" / "arguments.json").read_text())
    assert len(args.clusters) == 1 and any("too small to be a thought" in r for r in args.repairs)


# ------------------------------------------------------------------------------------------ 2-3. the angle, and choosing it once
def test_the_analogy_is_the_angle_and_the_argument_gets_one_comment_at_its_end(tmp_path):
    _, where = run(tmp_path, writer=writer_sequence(THOUGHT),
                   angles={"arg_0000": [ang(ANALOGY, type="analogy_check", why=WHY, value=9, novelty=8),
                                        ang("The 90% figure has no stated benchmark, so it cannot be checked at all", type="skeptical_challenge", value=6, novelty=5)]})
    sel = SelectionFile.model_validate_json((where / "commentary" / "selection.json").read_text())
    assert [c.category for c in sel.selected] == ["analogy_check"] and len(sel.selected) == 1
    assert any(d.status == "reserve" and d.category == "skeptical_challenge" for d in sel.decisions)      # the alternative is kept, not also used
    written = load(where, CommentaryFile, "commentary.json")
    assert len(written.items) == 1 and written.items[0].source_timestamp == pytest.approx(31.92, abs=0.01)   # after the argument, not after sentence 1


# ------------------------------------------------------------------------------------------ 4-5. writing and validating
def test_narration_is_rejected_with_reasons_and_the_rewrite_is_a_real_thought(tmp_path):
    llm, where = run(tmp_path, writer=writer_sequence(BOLD, DEFINE, THOUGHT))
    attempts = load(where, CommentaryFile, "commentary.json").attempts
    assert [a.outcome for a in attempts] == ["rejected", "rejected", "accepted"]
    assert "'bold claim'" in attempts[0].reason and "'we need more evidence'" in attempts[0].reason
    assert "explains what a named thing is" in attempts[1].reason or "'might not be as significant'" in attempts[1].reason
    assert attempts[2].quality.passed and attempts[2].quality.actual_thought and attempts[2].quality.adds_new_value
    assert attempts[2].quality.checked_by == "rules+model"                                       # the editor was consulted only for the draft that passed the rules
    assert llm.calls["judge"] == 1 and llm.calls["write"] == 3
    final = load(where, CommentaryFile, "commentary.json").items[0].script
    assert final == THOUGHT and "bold claim" not in final.lower() and "chess engine" not in final.lower()
    second_call = [p for p in llm.prompts if "Rejected by the editor" in p[-1]["content"]][0][-1]["content"]
    assert "narrator phrases" in second_call                                                     # the writer is told WHY, so it can improve


def test_the_writer_is_given_the_argument_the_angle_and_the_reasoning_not_one_sentence(tmp_path):
    llm, _ = run(tmp_path, writer=writer_sequence(THOUGHT))
    system, user = next(p for p in llm.prompts if "You just paused the video" in p[0]["content"])[0]["content"], \
        next(p for p in llm.prompts if "You just paused the video" in p[0]["content"])[-1]["content"]
    assert ANALOGY in system and WHY in system                                                   # the thought to develop, and why it matters
    assert "The comparison to a fixed-rules game may not carry over." in system                  # its own stress-test notes
    for part in ("90% of humans", "99%", "stockfish level", "chess program"):
        assert part in user
    assert "thinking aloud" in system and "Do NOT summarise" in system and "a modest, honest remark is better than none" in system
    assert "on the topic's own terms" in system and "'that's a bold claim'" in system           # any-topic persona + the phrases to avoid


def test_when_only_narration_is_available_nothing_is_said(tmp_path):
    """Quality over count: a short video is TRIED for a comment, but the quality check has the last word."""
    llm, where = run(tmp_path, writer=writer_sequence(BOLD))
    written = load(where, CommentaryFile, "commentary.json")
    assert written.items == [] and len(written.attempts) == 3 and all(a.outcome == "rejected" for a in written.attempts)
    assert any(s.stage == "quality" for s in written.skipped)
    assert llm.calls["judge"] == 0                                                               # never worth asking the editor about it


def test_generic_angles_never_even_reach_the_writer(tmp_path):
    llm, where = run(tmp_path, angles={"arg_0000": [ang("That's a bold claim and we need more evidence before believing it", value=9)]})
    sel = SelectionFile.model_validate_json((where / "commentary" / "selection.json").read_text())
    assert not sel.selected and "generic narration" in sel.decisions[0].reason and llm.calls["write"] == 0


def test_the_editor_can_reject_a_draft_only_when_it_scores_it_very_low(tmp_path):
    veto = {"adds_new_value": False, "conversational": True, "source_specific": True, "actual_thought": False,
            "generic_narration": True, "paraphrase": False, "score": 1, "reason": "Reads like a stock remark."}
    _, where = run(tmp_path, writer=writer_sequence(THOUGHT), judge=veto)
    written = load(where, CommentaryFile, "commentary.json")
    assert written.items == [] and "judge.score_floor" in [f.id for f in written.attempts[0].quality.failures]
    assert written.attempts[0].quality.checked_by == "rules+model"


# ------------------------------------------------------------------------------------------ the debug report answers "where did it fail?"
def test_the_debug_report_shows_every_step_in_the_requested_form(tmp_path):
    _, where = run(tmp_path, writer=writer_sequence(BOLD, THOUGHT))
    text = "\n".join(build_report(where))
    for label in ("ARGUMENT/CONTEXT", "- source time:", "- transcript context:", "- underlying claim:", "- argument cluster:",
                  "STRESS TEST", "POSSIBLE COMMENTARY ANGLES", "1. angle:", "type: analogy_check", "why interesting:", "value: 9",
                  "SELECTED ANGLE", "- reasoning:", "- interruption justified: yes", "GENERATED COMMENTARY", "- text:", "QUALITY CHECK",
                  "- adds_new_value:", "- conversational:", "- source_specific:", "- actual_thought:", "- generic_narration:", "- paraphrase:",
                  "- final_score/reason:", "REJECTION REASON:", "RESULT: a comment is in the final video"):
        assert label in text, label
    assert "'bold claim'" in text and "attempt 1: REJECTED" in text and "attempt 2: ACCEPTED" in text


def test_the_report_says_where_it_failed_when_nothing_is_selected(tmp_path):
    _, where = run(tmp_path, angles={})
    text = "\n".join(build_report(where))
    assert "(none: the model decided it had nothing worth adding)" in text and "- interruption justified: no" in text
    assert "RESULT: no comment for this argument" in text


def test_the_eval_command_runs_the_thinking_on_pasted_text(tmp_path, monkeypatch):
    from click.testing import CliRunner
    from commentary import cli as cli_module

    llm = ScriptedLLM(claim=CLAIM, angles={"arg_0000": [ang(ANALOGY, type="analogy_check", why=WHY, value=9, novelty=8)]},
                      writer=writer_sequence(THOUGHT))
    monkeypatch.setattr(cli_module, "default_providers", lambda config: providers(None, llm, None))
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"project: {{output_directory: {tmp_path}}}\n", encoding="utf-8")
    out = CliRunner().invoke(cli_module.cli, ["--config", str(cfg), "eval", str(FIXTURE), "--workdir", str(tmp_path / "w")])
    assert out.exit_code == 0, out.output
    assert "ARGUMENT/CONTEXT" in out.output and "QUALITY CHECK" in out.output and "RESULT: a comment is in the final video" in out.output
