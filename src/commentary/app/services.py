"""Application layer: the operations the CLI (and a future API) call.

No business logic lives in the CLI; it only parses arguments and prints results.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from commentary.config import AppConfig
from commentary.domain.media import MediaManifest
from commentary.domain.timeline import Timeline, load_timeline
from commentary.errors import ProjectError, RenderError, TimelineError
from commentary.logging_setup import add_file_log, get_logger
from commentary.media.probe import fingerprint_file, probe_audio_duration, probe_media
from commentary.media.sources import acquire_source
from commentary.pipeline.checkpoint import run_stage
from commentary.render.execute import ExecutionStats, execute_plan
from commentary.render.plan import RenderPlan, build_plan, required_audio_files
from commentary.render.validate import Check, validate_output
from commentary.storage.db import ProjectDB
from commentary.storage.workspace import DB_NAME, Workspace


@dataclass(frozen=True)
class RenderResult:
    status: str  # "ran" | "cached" | "dry-run"
    plan: RenderPlan
    output: Path | None = None
    manifest_path: Path | None = None
    checks: tuple[Check, ...] = ()
    stats: ExecutionStats | None = None


# --------------------------------------------------------------------------- projects
def create_project(source: str, *, name: str | None, config: AppConfig) -> Workspace:
    log = get_logger("INGEST")
    asset = acquire_source(source)
    log.info("probing %s", asset.path)
    manifest = probe_media(asset.path, ffprobe=config.tools.ffprobe)

    ws = Workspace.create(config.resolve_path(config.project.output_directory), name or asset.path.stem)
    add_file_log(ws.log_path)
    log.info("project created at %s", ws.root)

    def write_manifest() -> None:
        ws.manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    with ProjectDB(ws.db_path) as db:
        db.set_project(name or asset.path.stem, str(asset.path))
        run_stage(db, "ingest", manifest.fingerprint, write_manifest, outputs_exist=ws.manifest_path.is_file)
        db.record_artifact("ingest", "media_manifest", ws.relative(ws.manifest_path), ws.manifest_path.stat().st_size)
    v = manifest.video
    log.info(
        "%.2fs, %dx%d @ %s fps, audio: %s",
        manifest.duration, v.width, v.height, v.fps,
        f"{manifest.audio[0].sample_rate} Hz x{manifest.audio[0].channels}" if manifest.has_audio else "none",
    )
    return ws


def open_project(arg: str, config: AppConfig) -> Workspace:
    direct = Path(arg).expanduser()
    if direct.is_dir() and (direct / DB_NAME).is_file():
        ws = Workspace.open(direct)
    else:
        ws = Workspace.open(config.resolve_path(config.project.output_directory) / arg)
    add_file_log(ws.log_path)
    return ws


def verify_source(manifest: MediaManifest) -> Path:
    source = Path(manifest.path)
    if not source.is_file():
        raise ProjectError(f"the original source file is missing: {source}")
    if fingerprint_file(source) != manifest.fingerprint:
        raise ProjectError(f"the source file changed since this project was created: {source}. Create a new project for it.")
    return source


def load_manifest(ws: Workspace) -> MediaManifest:
    return _load_manifest(ws)


def _load_manifest(ws: Workspace) -> MediaManifest:
    if not ws.manifest_path.is_file():
        raise ProjectError("this project has no media manifest; create it with: commentary create <video>")
    return MediaManifest.model_validate_json(ws.manifest_path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- render
def render_project(
    ws: Workspace,
    config: AppConfig,
    *,
    timeline_file: Path | None = None,
    profile_name: str | None = None,
    force: bool = False,
    dry_run: bool = False,
) -> RenderResult:
    log = get_logger("RENDER")
    manifest = _load_manifest(ws)

    source = verify_source(manifest)

    if timeline_file is not None:
        loaded = load_timeline(timeline_file)  # validate before it touches the project
        ws.timeline_path.write_text(loaded.model_dump_json(indent=2), encoding="utf-8")
        log.info("timeline copied to %s", ws.timeline_path)
    if not ws.timeline_path.is_file():
        raise ProjectError(f"no timeline found at {ws.timeline_path}. Write one, or pass --timeline <file>.")
    timeline = load_timeline(ws.timeline_path)

    name, profile = config.get_profile(profile_name)
    sfx_paths = config.sound_effect_paths()
    files = required_audio_files(timeline, project_root=ws.root, sfx_enabled=config.sound_effects.enabled, sfx_paths=sfx_paths)
    durations: dict[Path, float] = {}
    fingerprints: dict[str, str] = {}
    for f in files:
        if not f.is_file():
            raise TimelineError(f"audio file not found: {f}")
        durations[f] = probe_audio_duration(f, ffprobe=config.tools.ffprobe)
        fingerprints[str(f)] = fingerprint_file(f)

    plan = build_plan(
        timeline=timeline, manifest=manifest, profile=profile, render=config.render, sfx=config.sound_effects,
        project_root=ws.root, sfx_paths=sfx_paths, audio_durations=durations,
    )
    log.info(
        "plan: %d pause(s), %d video segments, %d audio overlays -> %d frames (%.2fs) at %dx%d [%s]",
        len(timeline.pauses), len(plan.video), len(plan.overlays), plan.total_frames, plan.duration, profile.width, profile.height, name,
    )
    for note in plan.notes:
        log.warning(note)
    if dry_run:
        return RenderResult("dry-run", plan)

    output = ws.render_dir / f"{name}.mp4"
    manifest_out = ws.render_dir / f"{name}.render_manifest.json"
    work = ws.render_dir / "work" / name
    input_hash = hashlib.sha256(json.dumps({
        "timeline": timeline.content_hash(),
        "profile": profile.model_dump(mode="json"),
        "render": config.render.model_dump(mode="json"),
        "sfx": config.sound_effects.model_dump(mode="json"),
        "source": manifest.fingerprint,
        "audio": fingerprints,
    }, sort_keys=True).encode()).hexdigest()

    holder: dict[str, object] = {}

    def action() -> None:
        stats = execute_plan(
            plan=plan, source=source, manifest=manifest, profile=profile, render=config.render,
            ffmpeg=config.tools.ffmpeg, work_dir=work, output=output,
        )
        checks = validate_output(output, plan=plan, profile=profile, ffprobe=config.tools.ffprobe)
        _write_render_manifest(manifest_out, timeline, name, plan, stats, checks, manifest)
        failed = [c for c in checks if not c.passed]
        if failed:
            raise RenderError(
                "output validation failed (details in " + str(manifest_out) + "):\n"
                + "\n".join(f"  - {c.name}: {c.detail}" for c in failed)
            )
        holder["stats"], holder["checks"] = stats, tuple(checks)

    with ProjectDB(ws.db_path) as db:
        outcome = run_stage(db, f"render:{name}", input_hash, action, force=force, outputs_exist=output.is_file)
        if outcome.status == "cached":
            return RenderResult("cached", plan, output, manifest_out)
        db.record_artifact(f"render:{name}", "video", ws.relative(output), output.stat().st_size)
        db.record_artifact(f"render:{name}", "render_manifest", ws.relative(manifest_out), manifest_out.stat().st_size)

    stats = holder["stats"]
    assert isinstance(stats, ExecutionStats)
    log.info("wrote %s (%d segment(s) encoded, %d reused, %.1fs)", output, stats.segments_encoded, stats.segments_reused, stats.seconds)
    return RenderResult("ran", plan, output, manifest_out, holder["checks"], stats)  # type: ignore[arg-type]


def _write_render_manifest(path: Path, timeline: Timeline, profile_name: str, plan: RenderPlan,
                           stats: ExecutionStats, checks: list[Check], media: MediaManifest) -> None:
    path.write_text(json.dumps({
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "profile": profile_name,
        "source": {"path": media.path, "fingerprint": media.fingerprint, "duration_s": media.duration},
        "timeline_hash": timeline.content_hash(),
        "plan": plan.summary(),
        "execution": {"segments_encoded": stats.segments_encoded, "segments_reused": stats.segments_reused, "seconds": stats.seconds},
        "validation": [{"check": c.name, "passed": c.passed, "detail": c.detail} for c in checks],
    }, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- status
def project_status(ws: Workspace) -> dict:
    with ProjectDB(ws.db_path) as db:
        return {
            "root": str(ws.root),
            "project": db.get_project(),
            "stages": [s.__dict__ for s in db.list_stages()],
            "artifacts": [a.__dict__ for a in db.list_artifacts()],
        }
