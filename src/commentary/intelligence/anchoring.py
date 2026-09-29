"""THOUGHT -> NATURAL MOMENT. Where would a person actually say this, and is it about what was just said at all?

Two questions that used to be answered by accident:

  1. "Is this thought about THIS passage?"  Before, nothing checked. A thought lifted from a prompt example (or any
     free-floating idea) could be written, judged and spoken over a video it had nothing to do with; relevance was only
     a soft warning at the writing stage. Now every thought must be tied to words the speaker really said (its
     `trigger_quote`), or be lexically about the passage, or it is rejected here with a stated rule.
  2. "When would a human say it?"  Before, the moment was the end of a whole chunk (25+ words, often three sentences) or
     the end of the argument. Now the thought lands after the SENTENCE (beat) that prompted it.

No LLM in here: pure, deterministic, and every outcome carries a reason that ends up in the debug artifacts.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from commentary.domain.analysis import ArgumentCluster, Chunk, CommentaryAngle
from commentary.intelligence.quality import content_words

QUOTE_MATCH_MIN = 0.6        # share of the quote's content words that must be found in the beat(s) it points at
RELEVANCE_MIN_SHARED = 1     # content words a thought that made no quote must share with the passage (a free-floating thought shares none)
FABRICATED_QUOTE_MIN_SHARED = 2   # a quote that is NOT in the passage is a warning sign, so the fallback is stricter then
ECHO_TRIGRAM_MIN = 0.5       # share of a text's word-trigrams found in a prompt example: that is a copy, not a thought
_TOKEN = re.compile(r"[a-z0-9']+")


def _stem(word: str) -> str:
    return word[:5] if len(word) > 5 else word     # knows / knowledge / known -> know...; humanity / humans -> human


def _stems(text: str) -> set[str]:
    numbers = {t for t in _TOKEN.findall(text.lower()) if t.isdigit()}     # "90% of humans" and "the 90% figure" are about the same thing
    return {_stem(w) for w in content_words(text)} | numbers


def _trigrams(text: str) -> set[tuple[str, str, str]]:
    toks = _TOKEN.findall(text.lower())
    return {tuple(toks[i:i + 3]) for i in range(len(toks) - 2)}


@dataclass(frozen=True)
class Anchor:
    chunk: Chunk
    beat_index: int          # -1 = the end of the chunk (no beat information)
    at: float                # source time of the pause
    text: str                # the sentence the viewer has just heard
    method: str              # quote | after_chunk | argument_end
    detail: str


@dataclass(frozen=True)
class _Slot:
    chunk: Chunk
    beat_index: int
    text: str
    snap_at: float


def _slots(cluster: ArgumentCluster, by_chunk: dict[str, Chunk]) -> list[_Slot]:
    out: list[_Slot] = []
    for cid in cluster.chunk_ids:
        ch = by_chunk.get(cid)
        if ch is None:
            continue
        if ch.beats:
            out += [_Slot(ch, i, b.text, b.snap_at) for i, b in enumerate(ch.beats)]
        else:
            out.append(_Slot(ch, -1, ch.text, ch.snap_at))     # old chunk file: the chunk is the finest moment we know
    return out


def _find_quote(quote: str, slots: list[_Slot]) -> tuple[int, float] | None:
    """Index of the slot where the quote has just been said, and how well it matched.

    A quote may straddle two sentences; then the pause follows the second one. On ties the EARLIEST moment wins: a person
    reacts as soon as the thing has been said, not after it has been repeated."""
    q = _stems(quote)
    if not q:
        return None
    best: tuple[int, float] | None = None
    for i, slot in enumerate(slots):
        candidates = [(i, len(q & _stems(slot.text)) / len(q))]
        if i > 0:
            prev = len(q & _stems(slots[i - 1].text)) / len(q)
            pair = len(q & _stems(slots[i - 1].text + " " + slot.text)) / len(q)
            if pair > max(candidates[0][1], prev) + 1e-9:      # only counts when BOTH sentences are needed to say it
                candidates.append((i, pair))
        for idx, score in candidates:
            if best is None or score > best[1] + 1e-9:
                best = (idx, score)
    return best if best is not None and best[1] >= QUOTE_MATCH_MIN else None


def is_relevant(text: str, cluster: ArgumentCluster, minimum: int = RELEVANCE_MIN_SHARED) -> tuple[bool, int]:
    """Is this text lexically about the passage? Returns (yes/no, shared content words)."""
    passage = " ".join(x for x in (cluster.text, cluster.claim, cluster.analogy) if x)
    shared = len(_stems(text) & _stems(passage))
    return shared >= minimum, shared


def locate(angle: CommentaryAngle, cluster: ArgumentCluster, by_chunk: dict[str, Chunk]) -> tuple[Anchor | None, str, str]:
    """(anchor, rule, reason). anchor is None when the thought cannot be tied to the passage; rule/reason then say why."""
    slots = _slots(cluster, by_chunk)
    if not slots:
        return None, "anchor.no_source", "the argument has no source text to anchor to"
    quote = angle.trigger_quote.strip()
    if quote:
        hit = _find_quote(quote, slots)
        if hit is not None:
            s = slots[hit[0]]
            return (Anchor(s.chunk, s.beat_index, s.snap_at, s.text, "quote", f"quote found ({hit[1]:.0%} of its words) in {s.chunk.id}"),
                    "anchor.quote", "")
    ok, shared = is_relevant(angle.angle + " " + angle.why_interesting, cluster,
                             FABRICATED_QUOTE_MIN_SHARED if quote else RELEVANCE_MIN_SHARED)
    if not ok:
        why = "its quote was not found in the source and " if quote else "it has no quote from the source and "
        return None, "anchor.unrelated", (f"{why}it shares only {shared} content word(s) with the passage: it is not about what was just said")
    if angle.after_chunk and angle.after_chunk in cluster.chunk_ids:
        end = [s for s in slots if s.chunk.id == angle.after_chunk][-1]
        return (Anchor(end.chunk, end.beat_index, end.snap_at, end.text, "after_chunk", f"the model named {angle.after_chunk}"),
                "anchor.after_chunk", "")
    last = slots[-1]
    return (Anchor(last.chunk, last.beat_index, last.snap_at, last.text, "argument_end",
                   "no usable quote or chunk was given, so it lands at the end of the argument"), "anchor.argument_end", "")


def heard_and_next(cluster: ArgumentCluster, by_chunk: dict[str, Chunk], anchor_chunk: Chunk, beat_index: int) -> tuple[str, str]:
    """(everything of this argument the viewer has heard at the pause, what comes next inside the argument)."""
    heard: list[str] = []
    nxt: list[str] = []
    passed = False
    for cid in cluster.chunk_ids:
        ch = by_chunk.get(cid)
        if ch is None:
            continue
        parts = [b.text for b in ch.beats] if ch.beats else [ch.text]
        cut = len(parts) if (ch.id != anchor_chunk.id or beat_index < 0 or not ch.beats) else beat_index + 1
        if passed:
            nxt += parts
        elif ch.id == anchor_chunk.id:
            heard += parts[:cut]
            nxt += parts[cut:]
            passed = True
        else:
            heard += parts
    return " ".join(heard), " ".join(nxt)


def prompt_echo(text: str, examples: tuple[str, ...]) -> str | None:
    """The example this text copies, if it copies one. A thought that is a prompt example is not a thought about the video."""
    mine = _trigrams(text)
    norm = " ".join(_TOKEN.findall(text.lower()))
    for ex in examples:
        if not ex.strip():
            continue
        if norm and norm == " ".join(_TOKEN.findall(ex.lower())):
            return ex
        theirs = _trigrams(ex)
        if len(mine) >= 3 and len(theirs) >= 3 and len(mine & theirs) / len(mine) >= ECHO_TRIGRAM_MIN:
            return ex
    return None
