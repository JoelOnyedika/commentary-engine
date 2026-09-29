"""Transcript -> chunks (units of speech with exact timestamps).

HONEST NOTE: this chunker finds boundaries with sentence ends and pauses; it does not understand
ideas. Meaning (claim / explanation / example ...) is added afterwards by the LLM, per chunk. The
interface (Transcript in, ChunksFile out) is what the rest of the app depends on, so a smarter
chunker can replace this one without touching anything else.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from commentary.config import AnalysisConfig
from commentary.domain.analysis import Beat, Chunk, ChunksFile
from commentary.domain.transcript import Transcript
from commentary.errors import ProjectError

CHUNKER_NAME = "sentence-pause-v2"   # v2: chunks carry `beats` (sentence-level interruption points)
_SENTENCE_END = re.compile(r"[.!?\u2026][\"')\]]*$")
_LONG_GAP_S = 1.2
_SNAP_PAD_S = 0.12


@dataclass
class _W:
    text: str
    start: float
    end: float
    seg: int


def _flatten(transcript: Transcript) -> list[_W]:
    words: list[_W] = []
    for seg in transcript.segments:
        if seg.words:
            words += [_W(w.word.strip(), w.start, w.end, seg.id) for w in seg.words if w.word.strip()]
        elif seg.text.strip():
            # No word timestamps from the provider: spread the words evenly across the segment.
            tokens = seg.text.split()
            step = (seg.end - seg.start) / len(tokens)
            words += [_W(t, seg.start + i * step, seg.start + (i + 1) * step, seg.id) for i, t in enumerate(tokens)]
    return words


def _sentences(words: list[_W]) -> list[list[_W]]:
    out, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        if nxt is None or _SENTENCE_END.search(w.text) or nxt.start - w.end >= _LONG_GAP_S:
            out.append(cur)
            cur = []
    return out


def _split_long(sent: list[_W], target: int, max_words: int) -> list[list[_W]]:
    """A run-on 'sentence' longer than max_words is cut at the biggest pause near the target size."""
    pieces, pos = [], 0
    while len(sent) - pos > max_words:
        lo = pos + max(1, int(target * 0.6))
        hi = min(pos + int(target * 1.4), len(sent) - 1)
        cut = max(range(lo, max(hi, lo + 1)), key=lambda i: sent[i + 1].start - sent[i].end)
        pieces.append(sent[pos:cut + 1])
        pos = cut + 1
    pieces.append(sent[pos:])
    return pieces


def chunk_transcript(transcript: Transcript, cfg: AnalysisConfig, *, media_duration: float) -> ChunksFile:
    words = _flatten(transcript)
    if not words:
        raise ProjectError("no speech was found in the audio, so there is nothing to react to")

    sentences: list[list[_W]] = []
    for s in _sentences(words):
        sentences += _split_long(s, cfg.chunk_target_words, cfg.chunk_max_words) if len(s) > cfg.chunk_max_words else [s]

    # A chunk is built from whole sentences; the sentences are kept as beats so a thought can land after the ONE sentence
    # that prompted it instead of after everything that happens to share its chunk.
    groups: list[list[list[_W]]] = []
    cur: list[list[_W]] = []

    def size(g: list[list[_W]]) -> int:
        return sum(len(x) for x in g)

    for i, sent in enumerate(sentences):
        if cur and size(cur) + len(sent) > cfg.chunk_max_words:
            groups.append(cur)
            cur = []
        cur = cur + [sent]
        gap = sentences[i + 1][0].start - sent[-1].end if i + 1 < len(sentences) else float("inf")
        if size(cur) >= cfg.chunk_target_words or (size(cur) >= cfg.chunk_min_words and gap >= cfg.chunk_pause_seconds):
            groups.append(cur)
            cur = []
    if cur:
        if groups and size(cur) < cfg.chunk_min_words and size(groups[-1]) + size(cur) <= cfg.chunk_max_words + cfg.chunk_min_words:
            groups[-1] += cur
        else:
            groups.append(cur)

    def snap_after(last: _W, following: _W | None) -> float:
        next_start = following.start if following is not None else media_duration
        return max(min(last.end + min(_SNAP_PAD_S, max(0.0, (next_start - last.end) / 2)), media_duration), last.end)

    chunks: list[Chunk] = []
    for i, sents in enumerate(groups):
        g = [w for sent in sents for w in sent]
        end = g[-1].end
        following_chunk = groups[i + 1][0][0] if i + 1 < len(groups) else None
        beats = []
        for j, sent in enumerate(sents):
            nxt = sents[j + 1][0] if j + 1 < len(sents) else following_chunk
            beats.append(Beat(text=" ".join(w.text for w in sent), start=sent[0].start, end=sent[-1].end, snap_at=snap_after(sent[-1], nxt)))
        chunks.append(Chunk(
            id=f"chunk_{i:04d}", start=g[0].start, end=end, text=" ".join(w.text for w in g),
            word_count=len(g), segment_ids=sorted({w.seg for w in g}), snap_at=snap_after(g[-1], following_chunk), beats=beats,
        ))
    return ChunksFile(chunker=CHUNKER_NAME, source_duration=media_duration, chunks=chunks)
