"""How much of the video the model gets to see around a moment. The reasoning context is larger than the interruption point."""
from __future__ import annotations

from commentary.domain.analysis import Chunk


def text_before(chunks: list[Chunk], first: int, max_words: int = 90) -> str | None:
    """Speech just before chunk index `first`, up to ~max_words, whole chunks only."""
    picked: list[str] = []
    words = 0
    for c in reversed(chunks[:first]):
        picked.append(c.text)
        words += c.word_count
        if words >= max_words:
            break
    return " ".join(reversed(picked)) or None


def text_after(chunks: list[Chunk], last: int, max_words: int = 50) -> str | None:
    """Speech just after chunk index `last`, up to ~max_words, whole chunks only."""
    picked: list[str] = []
    words = 0
    for c in chunks[last + 1:]:
        picked.append(c.text)
        words += c.word_count
        if words >= max_words:
            break
    return " ".join(picked) or None
