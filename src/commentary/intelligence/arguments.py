"""Stage: what is being ARGUED? Groups consecutive chunks into arguments and states each one's underlying claim.

This is what stops the commentator from reacting sentence by sentence: an escalating series of sentences is ONE
argument, planned and commented on once.

The model proposes a grouping; the code makes it valid (consecutive, complete, non-overlapping) and merges groups
too small to be a thought. Every repair is recorded so a bad grouping is visible, not silent.
"""
from __future__ import annotations

from pathlib import Path

from commentary.config import AppConfig
from commentary.domain.analysis import ArgumentCluster, ArgumentDraft, ArgumentWindowOut, Chunk
from commentary.intelligence import prompts
from commentary.intelligence.cache import ItemCache, cache_key
from commentary.intelligence.structured import generate_structured
from commentary.logging_setup import get_logger
from commentary.providers.base import LLMProvider

_log = get_logger("ARGUMENTS")


def _partition(win: list[Chunk], out: ArgumentWindowOut | None, notes: list[str]) -> list[tuple[int, int, ArgumentDraft | None]]:
    """Turn the model's groups into a full, ordered partition of the window: [(first, last, draft)] in window indexes."""
    idx = {c.id: i for i, c in enumerate(win)}
    starts: dict[int, ArgumentDraft] = {}
    for d in (out.arguments if out else []):
        ids = sorted(idx[i] for i in d.chunk_ids if i in idx)
        if not ids:
            notes.append("ignored a group that named unknown chunks")
            continue
        if ids != list(range(ids[0], ids[-1] + 1)):
            notes.append(f"group {d.chunk_ids} was not consecutive; it now starts at {win[ids[0]].id}")
        starts.setdefault(ids[0], d)
    if not starts:
        notes.append("the model's grouping was unusable; the whole window is treated as one argument")
        return [(0, len(win) - 1, None)]
    keys = sorted(starts)
    if keys[0] != 0:
        notes.append(f"chunks before {win[keys[0]].id} were attached to the first group")
        starts[0] = starts.pop(keys[0])
        keys = sorted(starts)
    return [(k, (keys[j + 1] - 1 if j + 1 < len(keys) else len(win) - 1), starts[k]) for j, k in enumerate(keys)]


def _merge_small(chunks: list[Chunk], spans: list[list], min_words: int, notes: list[str]) -> list[list]:
    """spans: [[first, last, kind, claim, analogy, structure]] in global chunk indexes.

    A group too small to be a thought is merged into its smaller neighbour, smallest group first, so six similar sentences
    become three pairs rather than one blob. Filler is never merged into an argument."""
    def words(s) -> int:
        return sum(c.word_count for c in chunks[s[0]:s[1] + 1])

    stuck: set[int] = set()
    while len(spans) > 1:
        small = [i for i, s in enumerate(spans) if s[2] != "filler" and words(s) < min_words and id(s) not in stuck]
        if not small:
            break
        i = min(small, key=lambda k: words(spans[k]))
        neighbours = [j for j in (i - 1, i + 1) if 0 <= j < len(spans) and spans[j][2] != "filler"]
        if not neighbours:
            stuck.add(id(spans[i]))
            continue
        j = min(neighbours, key=lambda k: words(spans[k]))
        a, b = (spans[j], spans[i]) if j < i else (spans[i], spans[j])
        merged = [a[0], b[1], "argument" if "argument" in (a[2], b[2]) else a[2],
                  " Then: ".join(x for x in (a[3], b[3]) if x)[:500], " / ".join(x for x in (a[4], b[4]) if x)[:500],
                  " -> ".join(x for x in (a[5], b[5]) if x)[:300]]
        notes.append(f"merged {chunks[spans[i][0]].id}..{chunks[spans[i][1]].id} ({words(spans[i])} words) with a neighbouring group: "
                     f"too small to be a thought on its own (minimum {min_words} words)")
        spans[min(i, j):max(i, j) + 1] = [merged]
    return spans


def run_arguments(chunks: list[Chunk], llm: LLMProvider, config: AppConfig, *, cache: ItemCache,
                  failure_dir: Path) -> tuple[list[ArgumentCluster], list[str], int]:
    a = config.analysis
    spans: list[list] = []
    repairs: list[str] = []
    failed = 0
    step = a.argument_window_chunks
    starts = list(range(0, len(chunks), step))
    for n, start in enumerate(starts, 1):
        win = chunks[start:start + step]
        label = f"window {n}/{len(starts)} ({win[0].id}..{win[-1].id})"
        messages = prompts.arguments_messages(win, chunks[max(0, start - a.context_chunks):start])
        key = cache_key(prompts.ARGUMENTS_VERSION, llm.fingerprint, config.llm.temperature, a.max_tokens_arguments, messages)
        cached = cache.get(key)
        out = ArgumentWindowOut.model_validate(cached) if cached else None
        if out is not None:
            _log.info("%s: cached", label)
        else:
            _log.info("%s: asking the model to group the chunks into arguments", label)
            out = generate_structured(llm, ArgumentWindowOut, messages, max_tokens=a.max_tokens_arguments, temperature=config.llm.temperature,
                                      max_retries=config.llm.max_retries, failure_dir=failure_dir, tag=f"arguments_w{n:03d}")
            if out is not None:
                cache.put(key, out.model_dump(mode="json"))
        if out is None:
            failed += 1
        notes: list[str] = []
        for lo, hi, d in _partition(win, out, notes):
            spans.append([start + lo, start + hi, d.kind if d else "argument", d.claim if d else "", d.analogy if d else "", d.structure if d else ""])
        repairs += [f"{label}: {x}" for x in notes]

    spans = _merge_small(chunks, spans, a.argument_min_words, repairs)
    clusters = []
    for k, (lo, hi, kind, claim, analogy, structure) in enumerate(spans):
        members = chunks[lo:hi + 1]
        clusters.append(ArgumentCluster(
            id=f"arg_{k:04d}", chunk_ids=[c.id for c in members], start=members[0].start, end=members[-1].end, snap_at=members[-1].snap_at,
            text=" ".join(c.text for c in members), kind=kind, claim=claim, analogy=analogy, structure=structure))
    for r in repairs:
        _log.info("repair: %s", r)
    for c in clusters:
        _log.info("%s  %5.1fs-%-5.1fs  %d chunk(s)  [%s]  claim: %s", c.id, c.start, c.end, len(c.chunk_ids), c.kind, c.claim or "(none given)")
        if c.analogy:
            _log.info("           comparison: %s", c.analogy)
    return clusters, repairs, failed
