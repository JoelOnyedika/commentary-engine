"""The intelligence pipeline as resumable stages.

analyze:   extract_audio -> transcribe -> chunk -> understanding (watch the whole video once)
           -> arguments (what is argued) -> angles (what the commentator thinks about it)
generate:  select (rank + decide, NO duration ceiling) -> commentary -> tts -> timeline   (then `render` from M1)

Every stage writes an inspectable JSON artifact and is skipped when its input hash is unchanged.
Only ONE big model is in memory at any time: Whisper is released before the LLM loads, and the LLM
is released before Pocket TTS loads (this matters on an 8 GB machine).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel

from commentary.app import services
from commentary.app.debug_report import rejection_summary
from commentary.config import AppConfig
from commentary.domain.analysis import AnglesFile, ArgumentsFile, ChunksFile, UnderstandingFile
from commentary.domain.commentary import CommentaryFile, CommentaryStats, SelectionFile, Skipped
from commentary.domain.timeline import SoundIntent
from commentary.errors import MediaError, ProjectError, ProviderError
from commentary.intelligence import prompts
from commentary.intelligence.cache import ItemCache
from commentary.app.diagnostics import write_quality_reviews, write_thought_mapping
from commentary.intelligence.chunking import CHUNKER_NAME, chunk_transcript
from commentary.intelligence.commentary_gen import generate_commentary
from commentary.intelligence.angles import run_angles
from commentary.intelligence.arguments import run_arguments
from commentary.intelligence.understanding import run_understanding
from commentary.intelligence.planner import log_selection, select_candidates
from commentary.intelligence.timeline_builder import build_timeline
from commentary.logging_setup import get_logger
from commentary.media.audio import extract_audio_16k
from commentary.media.probe import probe_audio
from commentary.pipeline.checkpoint import run_stage
from commentary.providers.base import Providers, loaded
from commentary.providers.factory import default_providers
from commentary.domain.transcript import Transcript
from commentary.storage.db import ProjectDB
from commentary.storage.workspace import Workspace

_log = get_logger("PIPELINE")
_stt_log = get_logger("TRANSCRIBE")
_chunk_log = get_logger("CHUNK")
_angles_log = get_logger("ANGLES")


# ----------------------------------------------------------------------------- small helpers
def _h(*parts: object) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, model: BaseModel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(model.model_dump_json(indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _record(db: ProjectDB, ws: Workspace, stage: str, kind: str, path: Path) -> None:
    db.record_artifact(stage, kind, ws.relative(path), path.stat().st_size)


@dataclass(frozen=True)
class Paths:
    audio: Path
    transcript: Path
    chunks: Path
    understanding: Path
    arguments: Path
    angles: Path
    selection: Path
    commentary: Path
    voiced: Path
    cache: Path
    failures: Path
    thought_mapping: Path
    quality_reviews: Path

    @classmethod
    def of(cls, ws: Workspace) -> "Paths":
        r = ws.root
        return cls(r / "audio" / "audio_16k.wav", r / "transcript" / "transcript.json", r / "analysis" / "chunks.json",
                   r / "analysis" / "understanding.json", r / "analysis" / "arguments.json", r / "analysis" / "angles.json",
                   r / "commentary" / "selection.json", r / "commentary" / "commentary.json", r / "commentary" / "voiced.json",
                   r / "analysis" / "llm_cache", r / "logs" / "llm_failures",
                   r / "commentary" / "thought_mapping.json", r / "commentary" / "quality_reviews.json")


# ----------------------------------------------------------------------------- analyze
@dataclass(frozen=True)
class AnalyzeResult:
    stages: dict[str, str]
    chunks: int
    argument_windows: int
    understood_words: int = 0
    understanding_truncated: bool = False
    arguments: int = 0
    angles: int = 0
    arguments_with_angles: int = 0
    failed_arguments: int = 0
    failed_angles: int = 0
    stopped_after_chunking: bool = False


def _windows(n: int, size: int) -> int:
    return -(-n // size)


def analyze_project(ws: Workspace, config: AppConfig, providers: Providers | None = None, *,
                    force: bool = False, chunks_only: bool = False) -> AnalyzeResult:
    providers = providers or default_providers(config)
    manifest = services.load_manifest(ws)
    source = services.verify_source(manifest)
    if not manifest.has_audio:
        raise MediaError("this video has no audio track, so there is no speech to react to")
    p = Paths.of(ws)
    a = config.analysis
    stages: dict[str, str] = {}

    with ProjectDB(ws.db_path) as db:
        # 1. audio
        stages["extract_audio"] = run_stage(
            db, "extract_audio", _h("extract", manifest.fingerprint),
            lambda: (_log.info("extracting 16 kHz mono audio"), extract_audio_16k(source, p.audio, ffmpeg=config.tools.ffmpeg)),
            force=force, outputs_exist=p.audio.is_file).status
        _record(db, ws, "extract_audio", "audio", p.audio)

        # 2. transcription (Whisper is loaded only for this stage, then released)
        with loaded(providers.transcriber) as stt:
            def do_transcribe() -> None:
                tr = stt.transcribe(p.audio)
                tr.check_within(manifest.duration)
                if tr.word_count == 0:
                    raise ProjectError("no speech was found in the audio, so there is nothing to react to")
                _write_json(p.transcript, tr)
                words = [w for seg in tr.segments for w in seg.words]
                low = sum(1 for w in words if w.probability is not None and w.probability < 0.5)
                _stt_log.info("transcript: %d segment(s), %d word(s), language=%s, %d low-confidence word(s) (<50%%)",
                          len(tr.segments), tr.word_count, tr.language, low)
                text = " ".join(seg.text for seg in tr.segments)
                _stt_log.info("transcript text: %s%s", text[:400], " ..." if len(text) > 400 else "")
            stages["transcribe"] = run_stage(db, "transcribe", _h("transcribe", manifest.fingerprint, stt.fingerprint),
                                             do_transcribe, force=force, outputs_exist=p.transcript.is_file).status
        _record(db, ws, "transcribe", "transcript", p.transcript)

        # 3. chunking (deterministic)
        def do_chunk() -> None:
            tr = Transcript.model_validate_json(p.transcript.read_text(encoding="utf-8"))
            cf = chunk_transcript(tr, a, media_duration=manifest.duration)
            _write_json(p.chunks, cf)
            _chunk_log.info("%d chunk(s) from %d words (%s)", len(cf.chunks), tr.word_count, cf.chunker)
            for c in cf.chunks[:40]:
                _chunk_log.info("  %s  %6.1fs-%-6.1fs %3d words  %s", c.id, c.start, c.end, c.word_count, c.text[:80] + ("..." if len(c.text) > 80 else ""))
            if len(cf.chunks) > 40:
                _chunk_log.info("  ... and %d more (see analysis/chunks.json)", len(cf.chunks) - 40)
        stages["chunk"] = run_stage(
            db, "chunk", _h("chunk", _sha_file(p.transcript), CHUNKER_NAME, a.chunk_min_words, a.chunk_target_words,
                            a.chunk_max_words, a.chunk_pause_seconds, manifest.duration),
            do_chunk, force=force, outputs_exist=p.chunks.is_file).status
        _record(db, ws, "chunk", "chunks", p.chunks)

        chunks_file = ChunksFile.model_validate_json(p.chunks.read_text(encoding="utf-8"))
        chunks = chunks_file.chunks[: a.max_chunks] if a.max_chunks else chunks_file.chunks
        windows = _windows(len(chunks), a.argument_window_chunks)
        _log.info("analysis plan: %d chunk(s) -> %d argument-grouping call(s), then one stress-test call per argument (plus retries)",
                  len(chunks), windows)
        if chunks_only:
            return AnalyzeResult(stages, len(chunks), windows, stopped_after_chunking=True)

        if force:
            shutil.rmtree(p.cache, ignore_errors=True)
        cache = ItemCache(p.cache)
        chunks_sha = _sha_file(p.chunks)

        # 4 + 5. the LLM stages share one loaded model
        with loaded(providers.llm) as llm:
            def do_arguments() -> None:
                clusters, repairs, failed = run_arguments(chunks, llm, config, cache=cache, failure_dir=p.failures)
                if failed and failed == windows:
                    raise ProjectError(f"the model gave no valid grouping for any part of the video; see {p.failures} for what it returned")
                _write_json(p.arguments, ArgumentsFile(prompt_version=prompts.ARGUMENTS_VERSION, clusters=clusters, repairs=repairs, failed_windows=failed))
            stages["arguments"] = run_stage(
                db, "arguments", _h("arguments", chunks_sha, a.max_chunks, a.argument_window_chunks, a.argument_min_words, a.context_chunks,
                                    a.max_tokens_arguments, prompts.ARGUMENTS_VERSION, llm.fingerprint, config.llm.temperature),
                do_arguments, force=force, outputs_exist=p.arguments.is_file).status
            _record(db, ws, "arguments", "arguments", p.arguments)
            args_file = ArgumentsFile.model_validate_json(p.arguments.read_text(encoding="utf-8"))
            persona = config.commentary.persona or prompts.DEFAULT_PERSONA

            def do_understanding() -> None:
                _write_json(p.understanding, run_understanding(chunks, llm, config, cache=cache, failure_dir=p.failures))
            stages["understanding"] = run_stage(
                db, "understanding", _h("understanding", chunks_sha, a.max_understanding_words, a.max_tokens_understanding,
                                        prompts.UNDERSTANDING_VERSION, llm.fingerprint, config.llm.temperature),
                do_understanding, force=force, outputs_exist=p.understanding.is_file).status
            _record(db, ws, "understanding", "understanding", p.understanding)
            understanding_file = UnderstandingFile.model_validate_json(p.understanding.read_text(encoding="utf-8"))

            def do_angles() -> None:
                items, failed = run_angles(args_file.clusters, chunks, llm, config, cache=cache, failure_dir=p.failures,
                                           understanding=understanding_file.understanding)
                todo = [c for c in args_file.clusters if c.kind != "filler"]
                if todo and len(failed) == len(todo):
                    raise ProjectError(f"the model gave no valid answer for any argument; see {p.failures} for what it returned")
                _write_json(p.angles, AnglesFile(prompt_version=prompts.ANGLES_VERSION, items=items, failed_clusters=failed))
                _angles_log.info("%d angle(s) across %d of %d argument(s)", sum(len(i.angles) for i in items),
                                 sum(bool(i.angles) for i in items), len(todo))
            stages["angles"] = run_stage(
                db, "angles", _h("angles", chunks_sha, _sha_file(p.arguments), _sha_file(p.understanding), a.max_tokens_angles,
                                 prompts.ANGLES_VERSION, llm.fingerprint, config.llm.temperature, persona),
                do_angles, force=force, outputs_exist=p.angles.is_file).status
            _record(db, ws, "angles", "angles", p.angles)

    angles_file = AnglesFile.model_validate_json(p.angles.read_text(encoding="utf-8"))
    return AnalyzeResult(
        stages, len(chunks), windows, understood_words=understanding_file.words_seen, understanding_truncated=understanding_file.truncated,
        arguments=len(args_file.clusters), angles=sum(len(i.angles) for i in angles_file.items),
        arguments_with_angles=sum(bool(i.angles) for i in angles_file.items), failed_arguments=args_file.failed_windows,
        failed_angles=len(angles_file.failed_clusters))


# ----------------------------------------------------------------------------- generate
@dataclass(frozen=True)
class GenerateResult:
    stages: dict[str, str]
    selected: int
    written: int
    final: int
    stats: CommentaryStats
    skipped: list[Skipped] = field(default_factory=list)
    timeline_path: Path | None = None


def _commentary_cfg_key(config: AppConfig) -> str:
    return config.commentary.model_dump_json(exclude={"persona"})


def generate_project(ws: Workspace, config: AppConfig, providers: Providers | None = None, *, force: bool = False) -> GenerateResult:
    providers = providers or default_providers(config)
    manifest = services.load_manifest(ws)
    p = Paths.of(ws)
    for needed in (p.chunks, p.arguments, p.angles):
        if not needed.is_file():
            raise ProjectError(f"missing {needed.name}: run `commentary analyze` on this project first")
    c = config.commentary
    stages: dict[str, str] = {}
    chunks_file = ChunksFile.model_validate_json(p.chunks.read_text(encoding="utf-8"))
    args_file = ArgumentsFile.model_validate_json(p.arguments.read_text(encoding="utf-8"))
    angles_file = AnglesFile.model_validate_json(p.angles.read_text(encoding="utf-8"))
    persona = c.persona or prompts.DEFAULT_PERSONA

    with ProjectDB(ws.db_path) as db:
        # 1. selection (deterministic: rank + spacing only - no duration ceiling, no per-argument cap)
        def do_select() -> None:
            sel = select_candidates(args_file.clusters, angles_file.items, chunks_file.chunks, c, manifest.duration)
            _write_json(p.selection, sel)
            log_selection(sel, c, sum(len(i.angles) for i in angles_file.items), len(angles_file.items))
        stages["select"] = run_stage(db, "select", _h("select", _sha_file(p.angles), _sha_file(p.arguments), _sha_file(p.chunks), _commentary_cfg_key(config), manifest.duration),
                                     do_select, force=force, outputs_exist=p.selection.is_file).status
        _record(db, ws, "select", "selection", p.selection)
        selection = SelectionFile.model_validate_json(p.selection.read_text(encoding="utf-8"))

        # 2. writing + quality gate (LLM only loaded if there is something to write)
        cache = ItemCache(p.cache)
        if force:
            shutil.rmtree(p.cache, ignore_errors=True)
        with loaded(providers.llm) as llm:
            def do_commentary() -> None:
                if selection.selected:
                    items, skipped, attempts = generate_commentary(selection, args_file.clusters, chunks_file.chunks, llm, config,
                                                                   cache=cache, failure_dir=p.failures)
                else:
                    items, skipped, attempts = [], [], []
                out_file = CommentaryFile(prompt_version=prompts.COMMENTARY_VERSION, stats=selection.stats,
                                          items=items, skipped=selection.skipped + skipped, attempts=attempts)
                _write_json(p.commentary, out_file)
                for line in rejection_summary(selection, out_file):
                    get_logger("SUMMARY").info(line)
            stages["commentary"] = run_stage(
                db, "commentary", _h("commentary", _sha_file(p.selection), _sha_file(p.arguments), _sha_file(p.chunks), prompts.COMMENTARY_VERSION, prompts.JUDGE_VERSION,
                                     llm.fingerprint, config.llm.temperature, persona, _commentary_cfg_key(config), config.llm.max_retries),
                do_commentary, force=force, outputs_exist=p.commentary.is_file).status
        _record(db, ws, "commentary", "commentary", p.commentary)
        written = CommentaryFile.model_validate_json(p.commentary.read_text(encoding="utf-8"))
        write_thought_mapping(p.thought_mapping, selection, written)      # cheap and derived: rewritten every run, never stale
        write_quality_reviews(p.quality_reviews, written)

        # 3. voice (Pocket TTS loaded only if a line actually needs synthesizing)
        with loaded(providers.tts) as tts:
            def do_tts() -> None:
                items, dropped = _voice_items(ws, config, tts, written, p)
                final_s = round(sum((i.audio_duration or 0.0) for i in items), 3)
                stats = written.stats.model_copy(update={"final_seconds": final_s})
                _write_json(p.voiced, CommentaryFile(prompt_version=written.prompt_version, stats=stats, items=items,
                                                     skipped=written.skipped + dropped, attempts=written.attempts))
                _prune_unused_audio(ws, {i.audio for i in items if i.audio})
            stages["tts"] = run_stage(db, "tts", _h("tts", _sha_file(p.commentary), tts.fingerprint, c.lead_in_seconds, c.tail_seconds),
                                      do_tts, force=force, outputs_exist=p.voiced.is_file).status
        _record(db, ws, "tts", "voiced_commentary", p.voiced)
        voiced = CommentaryFile.model_validate_json(p.voiced.read_text(encoding="utf-8"))

        # 4. timeline (renderer-independent; uses MEASURED audio durations only)
        sounds = _available_sounds(config)
        def do_timeline() -> None:
            tl = build_timeline(voiced.items, c, available_sounds=sounds)
            ws.timeline_path.parent.mkdir(parents=True, exist_ok=True)
            ws.timeline_path.write_text(tl.model_dump_json(indent=2), encoding="utf-8")
            _log.info("timeline: %d interruption(s) -> %s", len(tl.pauses), ws.timeline_path)
            if not tl.pauses:
                _log.warning("no interruptions were worth making: rendering will just re-encode the source")
        stages["timeline"] = run_stage(db, "timeline", _h("timeline", _sha_file(p.voiced), c.lead_in_seconds, c.tail_seconds,
                                                          {k.value: v.value for k, v in c.reaction_sounds.items()}, sorted(s.value for s in sounds)),
                                       do_timeline, force=force, outputs_exist=ws.timeline_path.is_file).status
        _record(db, ws, "timeline", "timeline", ws.timeline_path)

    return GenerateResult(stages, len(selection.selected), len(written.items), len(voiced.items), voiced.stats,
                          skipped=voiced.skipped, timeline_path=ws.timeline_path)


def _available_sounds(config: AppConfig) -> set[SoundIntent]:
    if not config.sound_effects.enabled:
        return set()
    out = set()
    for intent, path in config.sound_effect_paths().items():
        if path.is_file():
            out.add(intent)
        else:
            _log.warning("sound effect %r is configured but the file is missing: %s (interruptions will play without it; "
                         "see 'Sound effects' in the README, or set sound_effects.enabled: false)", intent.value, path)
    return out


def _voice_items(ws: Workspace, config: AppConfig, tts, written: CommentaryFile, p: Paths):
    items = []
    dropped: list[Skipped] = []
    for n, item in enumerate(written.items, 1):
        name = f"{item.id}_{_h(item.script, tts.fingerprint)[:8]}.wav"
        out = ws.root / "commentary" / name
        if out.is_file():
            _log.info("%d/%d %s: audio already synthesized", n, len(written.items), item.id)
        else:
            _log.info("%d/%d %s: synthesizing %d words", n, len(written.items), item.id, item.word_count)
            try:
                tts.synthesize(item.script, out)
            except ProviderError as exc:
                raise ProviderError(
                    f"TTS failed for {item.id} (chunk {item.chunk_id}, source time {item.source_timestamp:.1f}s) in project "
                    f"{ws.root.name}: {exc}. Lines already synthesized are kept; re-run `commentary generate` to resume."
                ) from exc
        info = probe_audio(out, ffprobe=config.tools.ffprobe)   # the renderer measures the same way
        items.append(item.model_copy(update={"audio": ws.relative(out), "audio_duration": round(info.duration, 4),
                                             "sample_rate": info.sample_rate, "voice": str(config.tts.voice)}))
    return items, dropped


def _prune_unused_audio(ws: Workspace, keep: set[str]) -> None:
    for f in (ws.root / "commentary").glob("commentary_*_????????.wav"):
        if ws.relative(f) not in keep:
            f.unlink()


# ----------------------------------------------------------------------------- one command
def run_project(source: str, config: AppConfig, providers: Providers | None = None, *, name: str | None = None,
                profile_name: str | None = None, force: bool = False):
    providers = providers or default_providers(config)
    ws = services.create_project(source, name=name, config=config)
    analysis = analyze_project(ws, config, providers, force=force)
    generation = generate_project(ws, config, providers, force=force)
    rendered = services.render_project(ws, config, profile_name=profile_name, force=force)
    return ws, analysis, generation, rendered
