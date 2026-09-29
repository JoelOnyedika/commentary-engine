"""`commentary eval`: run the commentator's THINKING on a piece of text, with no video, TTS or render.

Paste a transcript into a .txt file (or give a transcript .json) and see what the real model makes of it: how it groups the
argument, what it notices, which angle it picks, what it writes, and whether the quality check accepts it. This is the quick
way to tune prompts and to check a case like the Stockfish one against the real model.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

from commentary.app.diagnostics import write_quality_reviews, write_thought_mapping
from commentary.config import AppConfig
from commentary.domain.analysis import AnglesFile, ArgumentsFile, ChunksFile, UnderstandingFile
from commentary.domain.commentary import CommentaryFile
from commentary.domain.transcript import Segment, Transcript, Word
from commentary.intelligence import prompts
from commentary.intelligence.angles import run_angles
from commentary.intelligence.arguments import run_arguments
from commentary.intelligence.understanding import run_understanding
from commentary.intelligence.cache import ItemCache
from commentary.intelligence.chunking import chunk_transcript
from commentary.intelligence.commentary_gen import generate_commentary
from commentary.intelligence.planner import log_selection, select_candidates
from commentary.providers.base import Providers, loaded


def transcript_from_text(text: str, *, seconds_per_word: float = 0.4, sentence_gap: float = 0.6, start: float = 0.0) -> Transcript:
    """Plain text -> a transcript with invented, evenly spaced timings (good enough to test the thinking)."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", " ".join(text.split())) if s.strip()]
    if not sentences:
        raise ValueError("the text is empty")
    t = start
    segments: list[Segment] = []
    for i, sentence in enumerate(sentences):
        words = []
        for w in sentence.split():
            words.append(Word(word=" " + w, start=round(t, 3), end=round(t + seconds_per_word, 3), probability=1.0))
            t += seconds_per_word
        segments.append(Segment(id=i, text=sentence, start=words[0].start, end=words[-1].end, words=words))
        t += sentence_gap
    return Transcript(language="en", duration=round(t + 0.5, 3), segments=segments)


def load_transcript(path: Path) -> Transcript:
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return Transcript.model_validate_json(raw)
    return transcript_from_text(raw)


def _write(path: Path, model) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(model.model_dump_json(indent=2), encoding="utf-8")


def evaluate_transcript(transcript: Transcript, config: AppConfig, providers: Providers, workdir: Path, *, fresh: bool = True) -> Path:
    """Runs chunk -> arguments -> angles -> select -> write -> quality check, writing the same artifacts a project would.
    Returns the directory to hand to build_report()."""
    if fresh:
        shutil.rmtree(workdir, ignore_errors=True)
    a = config.analysis
    duration = transcript.duration
    _write(workdir / "transcript" / "transcript.json", transcript)
    chunks_file = chunk_transcript(transcript, a, media_duration=duration)
    _write(workdir / "analysis" / "chunks.json", chunks_file)
    chunks = chunks_file.chunks
    cache = ItemCache(workdir / "analysis" / "llm_cache")
    failures = workdir / "logs" / "llm_failures"
    with loaded(providers.llm) as llm:
        clusters, repairs, failed = run_arguments(chunks, llm, config, cache=cache, failure_dir=failures)
        _write(workdir / "analysis" / "arguments.json",
               ArgumentsFile(prompt_version=prompts.ARGUMENTS_VERSION, clusters=clusters, repairs=repairs, failed_windows=failed))
        understanding = run_understanding(chunks, llm, config, cache=cache, failure_dir=failures)
        _write(workdir / "analysis" / "understanding.json", understanding)
        found, failed_clusters = run_angles(clusters, chunks, llm, config, cache=cache, failure_dir=failures,
                                            understanding=understanding.understanding)
        _write(workdir / "analysis" / "angles.json", AnglesFile(prompt_version=prompts.ANGLES_VERSION, items=found, failed_clusters=failed_clusters))
        sel = select_candidates(clusters, found, chunks, config.commentary, duration)
        log_selection(sel, config.commentary, sum(len(f.angles) for f in found), len(found))
        _write(workdir / "commentary" / "selection.json", sel)
        items, skipped, attempts = generate_commentary(sel, clusters, chunks, llm, config, cache=cache, failure_dir=failures)
        _write(workdir / "commentary" / "commentary.json",
               CommentaryFile(prompt_version=prompts.COMMENTARY_VERSION, stats=sel.stats, items=items, skipped=sel.skipped + skipped, attempts=attempts))
        done = CommentaryFile(prompt_version=prompts.COMMENTARY_VERSION, stats=sel.stats, items=items, skipped=sel.skipped + skipped, attempts=attempts)
        _write(workdir / "commentary" / "voiced.json", done)
        write_thought_mapping(workdir / "commentary" / "thought_mapping.json", sel, done)
        write_quality_reviews(workdir / "commentary" / "quality_reviews.json", done)
    return workdir
