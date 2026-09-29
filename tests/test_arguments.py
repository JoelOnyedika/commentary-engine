"""Argument grouping: the model proposes, the code makes the grouping valid and refuses to fragment a thought."""
from commentary.config import AppConfig
from commentary.domain.analysis import Chunk
from commentary.intelligence.arguments import run_arguments
from commentary.intelligence.cache import ItemCache

from fakes import ScriptedLLM


def chunks(words=(30, 30, 30, 30, 30, 30)):
    out, t = [], 0.0
    for i, w in enumerate(words):
        out.append(Chunk(id=f"chunk_{i:04d}", start=t, end=t + 8, text=f"Sentence {i} " + "word " * (w - 2), word_count=w, snap_at=t + 8.1))
        t += 9
    return out


def run(llm, tmp_path, cs=None, window=10, min_words=40):
    cfg = AppConfig.model_validate({"analysis": {"argument_window_chunks": window, "argument_min_words": min_words}})
    return run_arguments(cs or chunks(), llm, cfg, cache=ItemCache(tmp_path / "cache"), failure_dir=tmp_path / "fail")


def ids(c):
    return c.chunk_ids


def test_one_escalating_argument_stays_one_argument(tmp_path):
    llm = ScriptedLLM(claim="AI will beat almost every engineer at writing code", analogy="software engineering is like chess against Stockfish")
    clusters, repairs, failed = run(llm, tmp_path)
    assert len(clusters) == 1 and ids(clusters[0]) == [f"chunk_{i:04d}" for i in range(6)] and not failed
    assert clusters[0].claim.startswith("AI will beat") and "chess" in clusters[0].analogy
    assert clusters[0].start == 0.0 and clusters[0].snap_at == chunks()[-1].snap_at         # ends where the last sentence ends


def test_sentence_level_grouping_is_merged_back_into_thoughts_and_the_repair_is_recorded(tmp_path):
    singles = [[f"chunk_{i:04d}"] for i in range(6)]
    clusters, repairs, _ = run(ScriptedLLM(groups=singles), tmp_path)
    assert [len(c.chunk_ids) for c in clusters] == [2, 2, 2]                                # three pairs, not one blob and not six
    assert sum("too small to be a thought" in r for r in repairs) == 3
    assert "Then:" in clusters[0].claim                                                     # what each sentence claimed is kept


def test_groups_that_are_big_enough_are_respected(tmp_path):
    cs = chunks((45, 45, 45, 45))
    clusters, repairs, _ = run(ScriptedLLM(groups=[["chunk_0000", "chunk_0001"], ["chunk_0002", "chunk_0003"]]), tmp_path, cs)
    assert [ids(c) for c in clusters] == [["chunk_0000", "chunk_0001"], ["chunk_0002", "chunk_0003"]] and repairs == []


def test_a_grouping_with_gaps_and_a_late_start_is_repaired_into_a_full_partition(tmp_path):
    cs = chunks((45, 45, 45, 45))
    clusters, repairs, _ = run(ScriptedLLM(groups=[["chunk_0001"], ["chunk_0003"]]), tmp_path, cs)
    covered = [i for c in clusters for i in c.chunk_ids]
    assert covered == [f"chunk_{i:04d}" for i in range(4)]                                   # every chunk in exactly one argument, in order
    assert any("attached to the first group" in r for r in repairs)


def test_unknown_and_non_consecutive_groups_are_handled(tmp_path):
    cs = chunks((45, 45, 45))
    clusters, repairs, _ = run(ScriptedLLM(groups=[["chunk_0000", "chunk_0002"], ["chunk_9999"]]), tmp_path, cs)
    assert [i for c in clusters for i in c.chunk_ids] == ["chunk_0000", "chunk_0001", "chunk_0002"]
    assert any("not consecutive" in r for r in repairs) or len(clusters) == 1


def test_an_unusable_answer_becomes_one_argument_not_a_crash(tmp_path):
    clusters, repairs, failed = run(ScriptedLLM(garbage=lambda kind, n: True), tmp_path)
    assert len(clusters) == 1 and failed == 1 and any("unusable" in r for r in repairs)
    assert (tmp_path / "fail" / "arguments_w001.json").is_file()


def test_long_videos_are_grouped_window_by_window(tmp_path):
    llm = ScriptedLLM()
    clusters, _, _ = run(llm, tmp_path, chunks((45,) * 6), window=3)
    assert llm.calls["arguments"] == 2 and len(clusters) == 2                                # an argument never spans two windows


def test_results_are_cached(tmp_path):
    llm = ScriptedLLM()
    run(llm, tmp_path)
    before = dict(llm.calls)
    run(llm, tmp_path)
    assert dict(llm.calls) == before
