"""Thin command-line front end. Parses arguments, calls app.services, prints."""
from __future__ import annotations

import functools
from pathlib import Path

import click

from commentary import __version__
from commentary.app import pipeline, services
from commentary.app.debug_report import build_report
from commentary.app.evaluate import evaluate_transcript, load_transcript
from commentary.providers.factory import default_providers
from commentary.config import load_config
from commentary.errors import CommentaryError
from commentary.logging_setup import get_logger, setup_logging
from commentary.system_check import run_checks


def _say(message: str = "", *, err: bool = False) -> None:
    """Print one result line, and never let a console problem crash a job that has already finished.

    Likely cause on Windows (not reproducible on Linux): llama-cpp-python (with verbose=False) swaps the process's stdout/stderr file
    descriptors while it loads a model. click caches the console handle when it is imported, so afterwards its
    writes fail with "Windows error: 6" (invalid handle). The logging stream keeps working, so fall back to it.
    """
    try:
        click.echo(message, err=err)
    except OSError:
        log = get_logger("RESULT")
        (log.error if err else log.info)(message)


def _guard(fn):
    """Show intentional errors as one clean message (exit code 2), no traceback."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except CommentaryError as exc:
            _say(f"error: {exc}", err=True)
            raise SystemExit(2) from None
    return wrapper


@click.group()
@click.version_option(__version__)
@click.option("--config", "config_path", type=click.Path(path_type=Path, dir_okay=False), default=None,
              help="YAML config file (default: $COMMENTARY_CONFIG or ./commentary.yaml if present).")
@click.option("-v", "--verbose", is_flag=True, help="Show debug output, including every tool command.")
@click.pass_context
def cli(ctx: click.Context, config_path: Path | None, verbose: bool) -> None:
    """AI commentary / reaction video engine: watch a video, react to it, render the result."""
    setup_logging(verbose=verbose)
    ctx.obj = {"config_path": config_path}


def _config(ctx: click.Context):
    return load_config(ctx.obj["config_path"])


@cli.command()
@click.argument("source")
@click.option("--name", default=None, help="Project name (default: the video's file name).")
@click.pass_context
@_guard
def create(ctx: click.Context, source: str, name: str | None) -> None:
    """Create a project from a local video file and inspect it."""
    ws = services.create_project(source, name=name, config=_config(ctx))
    _say(f"project: {ws.root}")


@cli.command()
@click.argument("project")
@click.option("--timeline", "timeline_file", type=click.Path(path_type=Path, exists=True, dir_okay=False), default=None,
              help="Timeline JSON to use (copied into the project as timeline/timeline.json).")
@click.option("--profile", "profile_name", default=None, help="Output profile, e.g. youtube_16_9, shorts_9_16, square_1_1.")
@click.option("--force", is_flag=True, help="Re-render even if nothing changed.")
@click.option("--dry-run", is_flag=True, help="Validate and print the plan without running FFmpeg.")
@click.pass_context
@_guard
def render(ctx: click.Context, project: str, timeline_file: Path | None, profile_name: str | None, force: bool, dry_run: bool) -> None:
    """Render the project's timeline into a video."""
    config = _config(ctx)
    ws = services.open_project(project, config)
    result = services.render_project(ws, config, timeline_file=timeline_file, profile_name=profile_name, force=force, dry_run=dry_run)
    plan = result.plan
    if result.status == "dry-run":
        _say(f"plan OK: {plan.total_frames} frames ({plan.duration:.2f}s), {plan.width}x{plan.height}")
        for seg in plan.video:
            _say(f"  segment {seg.index}: {seg.kind:6s} {seg.frames:5d} frames  starts at output frame {seg.out_start_frame}")
        for ov in plan.overlays:
            _say(f"  overlay: {ov.kind:10s} {ov.label}  at sample {ov.start_sample}")
        return
    if result.status == "cached":
        _say(f"unchanged since last render (use --force to redo): {result.output}")
        return
    for check in result.checks:
        _say(f"  ok   {check.name}: {check.detail}")
    _say(f"output: {result.output}")


@cli.command()
@click.argument("project")
@click.option("--chunks-only", is_flag=True, help="Transcribe and chunk, then stop and show how many LLM calls the analysis will need.")
@click.option("--force", is_flag=True, help="Redo every analysis stage, ignoring cached results.")
@click.pass_context
@_guard
def analyze(ctx: click.Context, project: str, chunks_only: bool, force: bool) -> None:
    """Transcribe, chunk, and decide where an intelligent commentator could interrupt."""
    config = _config(ctx)
    ws = services.open_project(project, config)
    res = pipeline.analyze_project(ws, config, force=force, chunks_only=chunks_only)
    if res.stopped_after_chunking:
        _say(f"{res.chunks} chunks -> {res.argument_windows} argument-grouping call(s), then one stress-test call per argument (plus retries)")
        _say("to analyse only the start first, set analysis.max_chunks in the config")
        return
    _say(f"understood the video ({res.understood_words} word(s) seen" + (", truncated" if res.understanding_truncated else "") + f"); "
         f"analysed {res.chunks} chunks as {res.arguments} argument(s); the model found {res.angles} thought(s) worth considering "
         f"across {res.arguments_with_angles} of them. Choosing and writing happen in `generate`.")
    if res.failed_arguments or res.failed_angles:
        _say(f"note: {res.failed_arguments} window(s) had no valid grouping and {res.failed_angles} argument(s) no valid answer; "
             f"details in logs/llm_failures/")
    _say("next: commentary generate " + project)


@cli.command()
@click.argument("project")
@click.option("--force", is_flag=True, help="Redo every generation stage, ignoring cached results.")
@click.pass_context
@_guard
def generate(ctx: click.Context, project: str, force: bool) -> None:
    """Pick the interruptions worth making, write and voice them, and build the timeline."""
    config = _config(ctx)
    ws = services.open_project(project, config)
    res = pipeline.generate_project(ws, config, force=force)
    b = res.stats
    _say(f"selected {res.selected}, written {res.written}, kept after voicing {res.final} (no ceiling, no per-argument cap)")
    _say(f"commentary time: {(b.final_seconds if b.final_seconds is not None else b.planned_seconds):.1f}s of a {b.source_duration:.1f}s source")
    for s in res.skipped:
        _say(f"  not used: {s.chunk_id} [{s.stage}] {s.reason}")
    _say(f"timeline: {res.timeline_path}")
    _say("next: commentary render " + project)


@cli.command("eval")
@click.argument("transcript", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--workdir", type=click.Path(path_type=Path), default=None, help="Where to write the artifacts (default: projects/_eval_<name>).")
@click.pass_context
@_guard
def eval_cmd(ctx: click.Context, transcript: Path, workdir: Path | None) -> None:
    """Test the commentator's thinking on a transcript (.txt or transcript .json): no video, voice or render."""
    config = _config(ctx)
    tr = load_transcript(transcript)
    where = workdir or (config.resolve_path(config.project.output_directory) / f"_eval_{transcript.stem}")
    evaluate_transcript(tr, config, default_providers(config), where)
    for line in build_report(where, full=True):
        _say(line)
    _say("")
    _say(f"artifacts: {where}")


@cli.command()
@click.argument("project")
@click.option("--full", is_flag=True, help="Show the whole transcript, not just the first 40 segments.")
@click.pass_context
@_guard
def debug(ctx: click.Context, project: str, full: bool) -> None:
    """Explain what happened in a project: transcript, chunks, the model's ideas, and why each was used or not."""
    ws = services.open_project(project, _config(ctx))
    for line in build_report(ws, full=full):
        _say(line)


@cli.command()
@click.argument("source")
@click.option("--name", default=None)
@click.option("--profile", "profile_name", default=None)
@click.option("--force", is_flag=True)
@click.pass_context
@_guard
def run(ctx: click.Context, source: str, name: str | None, profile_name: str | None, force: bool) -> None:
    """Everything in one go: create, analyze, generate, render."""
    ws, analysis, generation, rendered = pipeline.run_project(source, _config(ctx), name=name, profile_name=profile_name, force=force)
    _say(f"{generation.final} interruption(s) in the final video")
    _say(f"output: {rendered.output}")


@cli.command()
@click.pass_context
@_guard
def doctor(ctx: click.Context) -> None:
    """Check ffmpeg, Python packages, model files and memory without loading any model."""
    marks = {"ok": "ok  ", "info": "info", "warn": "WARN", "fail": "FAIL"}
    results = run_checks(_config(ctx))
    for r in results:
        _say(f"[{marks[r.level]}] {r.name}: {r.detail}")
    if any(r.level == "fail" for r in results):
        raise SystemExit(1)


@cli.command()
@click.argument("project")
@click.pass_context
@_guard
def status(ctx: click.Context, project: str) -> None:
    """Show project stages and artifacts."""
    ws = services.open_project(project, _config(ctx))
    info = services.project_status(ws)
    proj = info["project"] or {}
    _say(f"project: {proj.get('name')}  ({info['root']})")
    _say(f"source:  {proj.get('source_ref')}")
    _say("stages:")
    for s in info["stages"] or []:
        line = f"  {s['name']:<22} {s['status']:<8} {s['finished_at'] or s['started_at'] or ''}"
        _say(line)
        if s["error"]:
            _say("    error: " + s["error"].splitlines()[0])
    _say("artifacts:")
    for a in info["artifacts"]:
        _say(f"  {a['kind']:<16} {a['path']}")


def main() -> None:
    cli()


if __name__ == "__main__":
    main()
