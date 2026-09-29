"""Stress-test and angle generation: one careful look per ARGUMENT, with the whole argument in view."""
from commentary.config import AppConfig
from commentary.domain.analysis import ArgumentCluster, Chunk
from commentary.intelligence.angles import run_angles
from commentary.intelligence.cache import ItemCache

from fakes import ScriptedLLM, ang

A = "The comparison hides that one side has fixed rules while the other starts by deciding what to build"


def setup():
    chunks = [Chunk(id=f"chunk_{i:04d}", start=i * 5.0, end=i * 5.0 + 4, text=f"Sentence {i} of the argument, said plainly.", word_count=7,
                    snap_at=i * 5.0 + 4.1) for i in range(5)]
    def cl(k, lo, hi, kind="argument"):
        m = chunks[lo:hi + 1]
        return ArgumentCluster(id=f"arg_{k:04d}", chunk_ids=[c.id for c in m], start=m[0].start, end=m[-1].end, snap_at=m[-1].snap_at,
                               text=" ".join(c.text for c in m), kind=kind, claim="It will beat people at it", analogy="A is like B",
                               structure="escalates")
    return chunks, [cl(0, 0, 2), cl(1, 3, 3, "filler"), cl(2, 4, 4)]


def run(llm, tmp_path):
    chunks, clusters = setup()
    return run_angles(clusters, chunks, llm, AppConfig(), cache=ItemCache(tmp_path / "cache"), failure_dir=tmp_path / "fail")


def test_each_argument_is_examined_once_with_the_whole_argument_in_view(tmp_path):
    llm = ScriptedLLM(angles={"arg_0000": [ang(A, type="analogy_check")], "arg_0002": [ang(A + " again, in other words")]})
    found, failed = run(llm, tmp_path)
    assert llm.calls["angles"] == 2 and not failed                                          # the filler argument is skipped
    prompt = next(p for p in llm.prompts if "arg_0000" in p[-1]["content"])
    user, system = prompt[-1]["content"], prompt[0]["content"]
    for i in range(3):
        assert f"Sentence {i} of the argument" in user                                       # all of it, not one sentence
    assert "Underlying claim: It will beat people at it" in user and "Comparison the speaker draws (examine this first): A is like B" in user
    assert "Sentence 3" in user and "chunk_0002" in user                                     # what comes next + chunk ids to interrupt after
    for question in ("premise:", "assumption:", "alternative:", "comparison:", "missing:", "consequence:", "expert_question:",
                     "what can I add here that the speaker did not already give"):
        assert question in system


def test_the_prompt_teaches_a_way_of_thinking_not_a_specific_answer(tmp_path):
    llm = ScriptedLLM(angles={"arg_0000": [ang(A)]})
    run(llm, tmp_path)
    system = " ".join(m["content"] for p in llm.prompts for m in p if m["role"] == "system")
    assert "an interesting claim is enough" in system and "Return an empty list ONLY for pure filler" in system
    assert "2 to 4" not in system and "no limit" in system                                  # no hidden cap on thoughts per argument
    assert "challenge ideas without reflex" in system and "Do not agree automatically and do not disagree automatically" in system
    assert "on its own terms" in system and "ANY topic" in system                           # any subject; software only when it helps
    assert "silence beats filler" not in system                                             # the old gatekeeper wording is gone
    assert "stockfish" not in system.lower() and "chess" not in system.lower()               # no test case leaked into the prompt
    assert "python" not in system.lower() and "javascript" not in system.lower()              # and no forced software examples


def test_an_argument_with_nothing_worth_adding_is_a_valid_answer(tmp_path):
    found, failed = run(ScriptedLLM(angles={}), tmp_path)
    assert [f.angles for f in found] == [[], []] and not failed and found[0].stress_test.premise


def test_bad_interruption_points_and_duplicate_angles_are_cleaned(tmp_path):
    llm = ScriptedLLM(angles={"arg_0000": [ang(A, after_chunk="chunk_0004"), ang(A.upper())]})   # outside the argument; same angle twice
    found, _ = run(llm, tmp_path)
    assert len(found[0].angles) == 1 and found[0].angles[0].after_chunk == "" and found[0].cluster_id == "arg_0000"


def test_a_valid_interruption_point_inside_the_argument_is_kept(tmp_path):
    found, _ = run(ScriptedLLM(angles={"arg_0000": [ang(A, after_chunk="chunk_0001")]}), tmp_path)
    assert found[0].angles[0].after_chunk == "chunk_0001"


def test_unusable_answers_are_reported_per_argument(tmp_path):
    found, failed = run(ScriptedLLM(garbage=lambda kind, n: True), tmp_path)
    assert found == [] and failed == ["arg_0000", "arg_0002"]
    assert (tmp_path / "fail" / "angles_arg_0000.json").is_file()


def test_results_are_cached(tmp_path):
    llm = ScriptedLLM(angles={"arg_0000": [ang(A)]})
    run(llm, tmp_path)
    before = dict(llm.calls)
    run(llm, tmp_path)
    assert dict(llm.calls) == before
