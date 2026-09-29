"""Stage 0: watch the whole video once and form a mental model of it, before reacting to any part of it.

This is what lets the commentator "already know where this is going": later stages (arguments, angles) are given
this understanding as context, so a thought can reference an earlier point, recognise an escalation, or hold off on
a moment that is only fully explained later - instead of discovering the video one window at a time.

Honest limitation: a 7B local model's context window cannot hold an arbitrarily long transcript in one call, so the
transcript is capped at `analysis.max_understanding_words` words (from the start of the video). Longer videos are
understood only that far; `UnderstandingFile.truncated` says so. A hierarchical (summarise-then-summarise) pass for
very long videos is future work - see DEVELOPER_GUIDE.md, section 15.
"""
from __future__ import annotations

from pathlib import Path

from commentary.config import AppConfig
from commentary.domain.analysis import Chunk, UnderstandingFile, VideoUnderstanding
from commentary.intelligence import prompts
from commentary.intelligence.cache import ItemCache, cache_key
from commentary.intelligence.structured import generate_structured
from commentary.logging_setup import get_logger
from commentary.providers.base import LLMProvider

_log = get_logger("UNDERSTANDING")


def _transcript_text(chunks: list[Chunk], max_words: int) -> tuple[str, int, bool]:
    words, used = [], 0
    for c in chunks:
        w = c.text.split()
        if used + len(w) > max_words and words:
            return " ".join(words), used, True
        words += w
        used += len(w)
    return " ".join(words), used, False


def run_understanding(chunks: list[Chunk], llm: LLMProvider, config: AppConfig, *, cache: ItemCache,
                      failure_dir: Path) -> UnderstandingFile:
    a = config.analysis
    text, words_seen, truncated = _transcript_text(chunks, a.max_understanding_words)
    messages = prompts.understanding_messages(text, truncated=truncated)
    key = cache_key(prompts.UNDERSTANDING_VERSION, llm.fingerprint, config.llm.temperature, a.max_tokens_understanding, messages)
    cached = cache.get(key)
    result = VideoUnderstanding.model_validate(cached) if cached else None
    if result is not None:
        _log.info("cached (%d word(s) seen%s)", words_seen, ", truncated" if truncated else "")
    else:
        _log.info("watching the video once before reacting to any of it (%d word(s)%s)", words_seen,
                  " - the first part; the rest was too long for one call" if truncated else "")
        result = generate_structured(llm, VideoUnderstanding, messages, max_tokens=a.max_tokens_understanding,
                                     temperature=config.llm.temperature, max_retries=config.llm.max_retries,
                                     failure_dir=failure_dir, tag="understanding")
        if result is not None:
            cache.put(key, result.model_dump(mode="json"))
    if result is None:
        _log.warning("no valid understanding from the model; later stages will reason with only the argument in front of them")
        result = VideoUnderstanding()
    else:
        _log.info("topic: %s", result.overall_topic or "(none given)")
        _log.info("thesis: %s", result.main_thesis or "(none given)")
        for a_ in result.major_arguments:
            _log.info("  major argument: %s", a_)
        for label, items in (("claim", result.claims), ("assumption", result.assumptions), ("comparison", result.comparisons),
                             ("contradiction", result.contradictions), ("misconception", result.potential_misconceptions),
                             ("missing context", result.missing_context), ("implication", result.interesting_implications)):
            for item in items:
                _log.info("  %s: %s", label, item)
    return UnderstandingFile(prompt_version=prompts.UNDERSTANDING_VERSION, understanding=result, words_seen=words_seen, truncated=truncated)
