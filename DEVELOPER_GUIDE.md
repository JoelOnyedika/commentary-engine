# Commentary Engine — Developer Guide

This document is written so that a developer who has never seen the project can take it over. It explains what the
product is, how the code is organised, how every file works, how the files connect, why the important decisions were
made, how to change things safely, and how to debug it. Read sections 1-4 first (about 15 minutes), then use section 5
as a reference while you work.

Everything here was checked against the code at the time of writing (240+ automated tests, `pytest` runs in ~35 s).
Where something is *not* verified (mostly: behaviour with the real AI models), this guide says so explicitly.

---

## Contents

1. [What this is](#1-what-this-is)
2. [Non-negotiable product rules](#2-non-negotiable-product-rules)
3. [Get running](#3-get-running)
4. [Architecture at a glance](#4-architecture-at-a-glance)
5. [File-by-file reference](#5-file-by-file-reference)
6. [Deep dive: the commentary intelligence](#6-deep-dive-the-commentary-intelligence)
7. [Deep dive: rendering](#7-deep-dive-rendering)
8. [Deep dive: state, checkpoints and caches](#8-deep-dive-state-checkpoints-and-caches)
9. [Configuration reference](#9-configuration-reference)
10. [Artifact reference (what is on disk)](#10-artifact-reference-what-is-on-disk)
11. [Testing guide](#11-testing-guide)
12. [Recipes: how to change things](#12-recipes-how-to-change-things)
13. [Debugging playbook](#13-debugging-playbook)
14. [Gotchas and lessons learned](#14-gotchas-and-lessons-learned)
15. [Status, limits and roadmap](#15-status-limits-and-roadmap)
16. [Glossary](#16-glossary)

---

## 1. What this is

**Commentary Engine** is a local-first command-line tool that turns a source video into a *reaction / commentary*
video. It watches (transcribes) the source, decides where an intelligent co-host would have something worth saying,
writes that commentary, voices it with a text-to-speech model, and renders a new video in which:

1. the source plays,
2. at a chosen moment the source **freezes** on its last frame,
3. an optional sound effect and the **commentary voice** play,
4. the source **resumes** exactly where it stopped.

Design intent (from the original master specification):

* The **source video is always the visual foundation.** There is no avatar, character or on-screen presenter, ever.
* The commentary is the product. The commentator is a **co-host** with an engineer's habits of mind (assumptions,
  evidence, tradeoffs, failure modes) who can react to **any topic** (biology, history, security, economics, software...).
  Engineering is a perspective, not a topic: software references appear only when they explain the point better than
  the topic's own terms.
* The LLM only ever produces **structured intent** (JSON). Deterministic code validates it, ranks it, enforces budget and
  spacing, and builds the timeline. **No model output ever reaches a command line.**
* Everything is **local**: transcription (faster-whisper), reasoning (a GGUF model through llama.cpp, developed against
  Qwen 2.5 7B Instruct Q4_K_M), speech (Pocket TTS), rendering (FFmpeg). No paid APIs.
* Everything is **inspectable and resumable**: every stage writes a JSON artifact, every stage is checkpointed, and
  `commentary debug` explains every decision.

The target machine that drove many decisions: a Windows PC with **8 GB of RAM**, CPU only. The code is written so that
only one big model is in memory at a time, and so that upgrading hardware only changes configuration.

## 2. Non-negotiable product rules

These come from the specification and the product owner. Do not violate them without an explicit decision.

| Rule | Where it is enforced |
|---|---|
| Original media is **never modified** | Source used in place (`media/sources.py`); all output goes under the project dir |
| No AI-generated character / presenter | Nothing in the render pipeline can draw one; timeline has only PAUSE / COMMENTARY / SFX |
| LLM output is untrusted structured intent | `intelligence/structured.py` parses + validates; `domain/*` pydantic models |
| No model text on a command line | `media/tools.run_tool` takes argv lists, `shell=False`; `render/ffmpeg.py` builders only use validated numbers/paths; `tests/test_ffmpeg_argv.py` |
| The commentator must add value beyond the source | `intelligence/quality.py` + the editor call in `commentary_gen.py` |
| Not a manufactured contrarian; it tests claims, neither accepts nor attacks by reflex | Persona + stress-test prompt in `prompts.py`; agreement-with-reason is a first-class angle type |
| Expertise is a perspective, not a topic constraint | `DEFAULT_PERSONA`, the `forced_expertise` rule (`quality.forced_software`), topic fixtures in `tests/fixtures/` |
| Commentary length/count are OUTPUTS of reasoning, never a percentage-of-source or per-argument INPUT | No ceiling, no cap anywhere in `planner.py`/`config.py`; the only limits are a single quality floor and spacing |
| The commentator watches the whole video before reacting to any of it | `intelligence/understanding.py` runs once, before any thought is generated, and is threaded into every angle call |
| Timing math uses **measured** audio, not estimates | `timeline_builder` uses measured durations; `CommentaryStats.final_seconds` is reporting only |
| Deterministic, frame-exact rendering | `render/plan.py` (integer frames, `Fraction` seconds) |
| One heavy model in memory at a time | `providers/base.loaded()`; pipeline structure; `test_only_one_model_is_alive_at_a_time` |
| All intermediate artifacts persisted and inspectable | `Paths` in `app/pipeline.py`; section 10 |
| Nothing is discarded silently | Every angle gets a `Decision` with the exact rule; every rejected draft is logged with text, rule and confidence |

## 3. Get running

Requirements: Python 3.10+, FFmpeg and FFprobe on PATH (with `libx264`), and for real runs a GGUF model file.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt   # AI libraries + this project (editable). See "wheel" note below.
pip install pytest numpy scipy    # or: pip install -e ".[dev]"
```

`requirements.txt` includes `--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu`, which gives prebuilt
CPU wheels for `llama-cpp-python` (no C++ compiler needed). `pocket-tts` pulls in PyTorch (large download); that is its
own requirement, not a choice of this project.

```bash
cp config.example.yaml commentary.yaml     # then set llm.model_path to your .gguf file
commentary doctor                          # checks ffmpeg, packages, model file, RAM: loads NO model

commentary create my_video.mp4 --name demo
commentary analyze demo --chunks-only      # transcribe + chunk, print the number of LLM calls, stop
commentary analyze demo                    # arguments + angles
commentary generate demo                   # select, write, quality-check, voice, build the timeline
commentary render demo --profile shorts_9_16
commentary debug demo                      # the whole story, argument by argument
commentary run my_video.mp4                # all of the above

commentary eval tests/fixtures/elon_stockfish.txt   # test the commentator's THINKING on pasted text, no video/TTS
```

Run the tests:

```bash
pytest                    # everything (needs ffmpeg for the "media" tests)
pytest -m "not media"     # pure unit tests only (no ffmpeg needed)
pytest tests/test_creator_philosophy.py -q
```

The first real run downloads the Whisper model and the Pocket TTS model/voice from Hugging Face (needs internet once).

## 4. Architecture at a glance

### 4.1 Layers

```
                       cli.py  (thin: parse args, call, print via _say)
                         │
        ┌────────────────┼───────────────────────────────────────────┐
        ▼                ▼                                           ▼
  app/services.py   app/pipeline.py                     app/debug_report.py, app/evaluate.py
  (create, render,  (analyze / generate / run:           (read artifacts / run the thinking
   status)           resumable stages)                    without media)
        │                │
        │        ┌───────┴────────────────────────────┐
        │        ▼                                    ▼
        │   intelligence/*                       providers/*
        │   (chunking, arguments, angles,        (Whisper, llama.cpp, Pocket TTS
        │    planner, prompts, quality,           behind Protocols; lazy load; close())
        │    commentary_gen, structured...)
        ▼
  render/*  (plan → ffmpeg argv → execute → validate)        media/*  (probe, audio, sources, tools)
        │                                                          │
        └───────────────► domain/*  (pydantic models: the shared vocabulary) ◄──────┘
                                   │
                    storage/*  (workspace layout, SQLite state)   pipeline/checkpoint.py (run_stage)
                    config.py  errors.py  logging_setup.py  paths.py  system_check.py
```

Rules of the road:

* **`domain/`** imports nothing from the rest of the app (except `errors`, `paths`). It is the shared vocabulary.
* **`intelligence/`** never talks to a vendor library; it takes an `LLMProvider` (a Protocol). It never touches ffmpeg.
* **`render/`** never talks to an AI model. `plan.py` is pure (no disk, no ffmpeg); side effects live in `execute.py`.
* **`providers/`** are the only place vendor libraries (`faster_whisper`, `llama_cpp`, `pocket_tts`) are imported, lazily.
* **`app/`** orchestrates. It is the only layer that knows about stages, checkpoints and file locations.
* **`cli.py`** contains no logic, only argument parsing and printing.

### 4.2 End-to-end data flow

```
source video
   │  commentary create                    services.create_project
   ▼
[ingest]         ffprobe → metadata/manifest.json  (+ project.db, logs/commentary.log)
   │  commentary analyze                   pipeline.analyze_project
   ▼
[extract_audio]  ffmpeg → audio/audio_16k.wav
[transcribe]     faster-whisper → transcript/transcript.json      (words + timestamps)
[chunk]          deterministic → analysis/chunks.json             (~25-word units + snap_at)
[arguments]      LLM → analysis/arguments.json                    (chunks grouped into arguments + claim + comparison)
[understanding]  LLM, ONE call → analysis/understanding.json      (topic, thesis, major arguments, claims, assumptions... - watched once, before any thought)
[angles]         LLM → analysis/angles.json                       (stress test + thoughts per argument, informed by the global understanding)
   │  commentary generate                  pipeline.generate_project
   ▼
[select]         code → commentary/selection.json                 (a Decision for EVERY thought, with the exact rule - NO duration ceiling, NO per-argument cap)
[commentary]     LLM writer + rules + LLM editor → commentary/commentary.json (drafts, attempts, verdicts)
[tts]            Pocket TTS → commentary/commentary_NNN_<hash>.wav + commentary/voiced.json (measured audio)
[timeline]       code → timeline/timeline.json                    (PAUSE_SOURCE / SOUND_EFFECT / COMMENTARY)
   │  commentary render                    services.render_project
   ▼
[render:<profile>]  plan → segments → concat → audio mix → mux → render/<profile>.mp4 (+ render manifest, validation)
```

The **timeline** (`timeline/timeline.json`) is the contract between "thinking" and "rendering". The intelligence layer writes
it, the renderer reads it, and a human can also write one by hand (`examples/timeline.example.json`) to use the renderer alone.

### 4.3 The models are used in three separate phases (memory rule)

```
analyze:  Whisper (loaded, used, released)  →  LLM (loaded once for arguments + angles, released)
generate: LLM (loaded once for writing + editor calls, released)  →  Pocket TTS (loaded only if a line needs voicing, released)
render:   FFmpeg only
```

`providers/base.loaded()` is a context manager that creates a provider, yields it and **always** calls `close()`.
The tests assert the ordering (`test_only_one_model_is_alive_at_a_time`).

### 4.4 Repository layout

```
commentary-engine/
├── README.md                    user-facing guide (install, use, config, troubleshooting)
├── DEVELOPER_GUIDE.md           this file
├── pyproject.toml               package metadata, `commentary` entry point, pytest config, "media" marker
├── requirements.txt             one-command install (AI libs + editable project)
├── config.example.yaml          documented example config (copy to commentary.yaml)
├── commentary.dev.yaml          fast-first-run config (small Whisper, first 8 chunks)
├── assets/                      put optional sound-effect files here (PUT_SOUNDS_HERE.txt explains)
├── examples/timeline.example.json   a hand-written timeline (used by tests/test_examples.py)
├── src/commentary/              the package (section 5)
└── tests/                       the test suite + topic fixtures (section 11)
```

---

## 5. File-by-file reference

Notation: **Reads** / **Writes** = files on disk; **Used by** = who calls it. "Watch out" lists things that have bitten
people (or would). Line counts are approximate.

### 5.1 Top level of `src/commentary/`

#### `cli.py` (~230 lines) — the command-line front end
* **Purpose:** parse arguments (click), load the config, call the application layer, print results. No logic lives here.
* **Commands:** `create`, `render`, `analyze` (`--chunks-only`, `--force`), `generate` (`--force`), `run`, `eval`, `debug`
  (`--full`), `doctor`, `status`. Global options: `--config`, `-v/--verbose` (DEBUG logs incl. raw model replies).
* **Key helpers:**
  * `_say(message, err=False)` — prints one line with `click.echo`, and **falls back to the logger if the console is
    broken**. This exists because on Windows llama-cpp-python swaps the process's stdout file descriptors while loading
    a model (`verbose=False`), and click caches the console handle at import, so later writes fail with
    `OSError: Windows error: 6`. Every user-facing line must go through `_say`; `tests/test_cli_output.py` enforces it.
  * `_guard(fn)` — turns intentional errors (`CommentaryError`) into one clean message and exit code 2 (no traceback).
  * `_config(ctx)` — loads the YAML config once per invocation.
* **Used by:** the `commentary` console script (`pyproject.toml` → `commentary.cli:main`).
* **Watch out:** add new commands by calling a function in `app/` and printing with `_say`. Do not put logic here.

#### `config.py` (~260 lines) — validated configuration
* **Purpose:** YAML in, typed pydantic models out. Unknown keys are **errors** (`extra="forbid"`), which catches typos.
* **Models:** `RenderProfile`, `ProjectConfig`, `ToolsConfig`, `RenderConfig`, `SoundEffectsConfig`, `TranscriptionConfig`,
  `LLMConfig`, `TTSConfig`, `AnalysisConfig`, `CommentaryConfig`, and the root `AppConfig`.
* **Key methods:** `AppConfig.resolve_path()` (relative paths resolve against the **config file's folder**, absolute paths
  such as `D:/models/x.gguf` work), `all_profiles()` (built-ins `youtube_16_9`, `shorts_9_16`, `square_1_1` + user profiles),
  `get_profile(name)`, `llm_model_path()` (raises a clear `ConfigError` if unset), `sound_effect_paths()`.
* **`load_config(path)`** order: explicit path → `$COMMENTARY_CONFIG` → `./commentary.yaml` → built-in defaults.
* **Deprecated keys** are dropped with a warning by `before` validators (`AnalysisConfig._renamed_keys` for
  `understand_window`, `opportunity_window`, `max_tokens_understand`, `max_tokens_opportunity`;
  `CommentaryConfig._renamed_keys` for `min_value_threshold`). This keeps old user config files loading.
* **Reference:** section 9. **Watch out:** anything that changes generation must also be part of the relevant stage
  hash in `app/pipeline.py` (see section 8), or the change will not invalidate cached results.

#### `errors.py` — intentional errors
`CommentaryError` (base) → `ConfigError`, `ProjectError`, `MediaError`, `TimelineError`, `RenderError`, `ProviderError`,
`ToolError` (carries `argv`, `returncode`, `stderr_tail`). Raise these for *expected* failures; `cli._guard` prints them
cleanly. Anything else is a bug and shows a traceback.

#### `logging_setup.py` — stage-tagged logging
`get_logger("STAGE")` → logger `commentary.STAGE`, printed as `[STAGE] message`. `setup_logging(verbose, log_file)` sets the
console handler on **stderr** (INFO, or DEBUG with `-v`) and turns propagation **off** for the `commentary` logger.
`add_file_log()` also writes the run to `projects/<name>/logs/commentary.log` (DEBUG). Stage tags in use: INGEST,
TRANSCRIBE, CHUNK, ARGUMENTS, ANGLES, SELECTION, COMMENTARY, LLM, TTS, TIMELINE, RENDER, PIPELINE, CHECKPOINT, TOOLS, CONFIG.
**Watch out:** in tests, `caplog` cannot see these records once `setup_logging` has run (propagation is off); attach your
own handler to the `commentary` logger (see the `log_lines` fixture in `tests/test_pipeline_fakes.py`).

#### `paths.py` — path safety for untrusted input
`safe_relative_path` (rejects absolute paths, drive letters, `..`, NUL bytes), `resolve_inside(root, rel)` (refuses anything
that escapes the root), `slugify` (safe project directory names). Used by `domain/timeline.py` to validate the `audio` path
of every COMMENTARY event, and by `storage/workspace.py`.

#### `system_check.py` — `commentary doctor`
`run_checks(config)` returns `CheckResult(name, level, detail)` rows without loading any model: Python version, ffmpeg/ffprobe
and `libx264`, importability of `faster_whisper` / `llama_cpp` / `pocket_tts`, RAM (`memory_info()`: Windows
`GlobalMemoryStatusEx`, Linux `/proc/meminfo`, macOS `sysctl`), the LLM model file and a memory warning if the model is a big
share of RAM, Whisper model (local folder or "downloads on first use"), TTS voice, sound-effect files, and **`config_overrides()`: every `analysis:`/`commentary:` setting in your config that differs from the built-in default** (a config copied from an old example can silently make the commentator stricter than intended).
**Watch out:** doctor never downloads models. Downloads happen on first real use (`analyze` for Whisper, `generate` for TTS).

### 5.2 `app/` — orchestration

#### `app/services.py` (~200 lines) — operations the CLI (and a future API) call
* `create_project(source, name, config)` → acquires the source (`media/sources`), probes it (`media/probe`), creates the
  workspace, opens the project log, records the `ingest` stage and writes `metadata/manifest.json`.
* `open_project(arg, config)` — a project name or path → `Workspace`.
* `verify_source(manifest)` — the original file still exists and its fingerprint is unchanged (else `ProjectError`).
* `load_manifest(ws)`.
* `render_project(ws, config, timeline_file, profile_name, force, dry_run)` — validates the timeline, measures every audio
  file with ffprobe, builds the frame-exact plan (`render/plan`), and runs it as the checkpointed stage `render:<profile>`
  whose input hash covers timeline content, profile, render/sfx config, source fingerprint and audio fingerprints. Then
  validates the output (`render/validate`) and writes `render/<profile>.render_manifest.json`. `dry_run=True` returns the plan only.
* `project_status(ws)` — stages and artifacts from the SQLite DB.
* **Used by:** `cli.py`, `app/pipeline.py` (`load_manifest`, `verify_source`, `create_project`, `render_project`).

#### `app/pipeline.py` (~360 lines) — the intelligence pipeline as resumable stages
This is the hub. Read it top to bottom once.
* **`Paths.of(ws)`** — every artifact path in one place (audio, transcript, chunks, arguments, angles, selection,
  commentary, voiced, `analysis/llm_cache`, `logs/llm_failures`).
* **`analyze_project(ws, config, providers=None, force=False, chunks_only=False)`** → `AnalyzeResult`. Stages:
  `extract_audio` → `transcribe` (Whisper loaded only inside this stage) → `chunk` → *(LLM loaded once)* `arguments` → `angles`.
  `chunks_only=True` stops after chunking and reports the number of LLM calls the analysis will need.
* **`generate_project(ws, config, providers=None, force=False)`** → `GenerateResult`. Stages: `select` → `commentary`
  *(LLM)* → `tts` *(Pocket TTS, only loaded if a line needs synthesising)* → `timeline`.
* **`run_project(source, ...)`** — create + analyze + generate + render.
* **Stage input hashes** (`_h(...)`) decide whether a stage re-runs: they combine upstream artifact SHA-256s, the relevant
  config values, prompt versions, and provider `fingerprint`s. See section 8.
* **`_voice_items`** — synthesises each line to `commentary/<id>_<hash8>.wav` (hash of script + TTS fingerprint), reuses an
  existing file, measures the real duration with ffprobe, and raises a `ProviderError` that names the failing commentary id
  and chunk. `_prune_unused_audio` deletes voice files no longer referenced.
* **Failure model:** `run_stage` records a failed stage and re-raises. Re-running resumes: finished stages are skipped, finished
  LLM windows/arguments/drafts come from the item cache.
* **Providers are injectable:** `Providers(transcriber, llm, tts)` are *factories*. Tests pass fakes; production uses
  `providers.factory.default_providers(config)`.

#### `app/evaluate.py` — `commentary eval`
Runs the commentator's thinking on text only (no media, DB, TTS or render): `transcript_from_text()` invents even timings for
plain text, `load_transcript()` accepts `.txt` or a transcript `.json`, `evaluate_transcript()` runs chunk → arguments → angles →
select → write → quality check and writes the same artifacts a project would (so `build_report` works on the result).
This is the fastest way to tune prompts against the **real** model and to test a topic without a video.

#### `app/debug_report.py` — `commentary debug`
`build_report(project_or_dir, full=False)` returns report lines from files already on disk: transcript stats (with
low-confidence words), chunks, arguments (and every repair the code made), then per argument: ARGUMENT/CONTEXT, STRESS TEST,
POSSIBLE COMMENTARY ANGLES, SELECTED ANGLE (with the exact rule and "interruption justified"), GENERATED COMMENTARY,
QUALITY CHECK, REJECTION REASON, RESULT; and a summary. `rejection_summary()` counts discarded content by exact rule — the
first thing to read when a video gets few comments. It never touches a model.

### 5.3 `domain/` — the shared vocabulary (pydantic models)

#### `domain/media.py`
`VideoInfo` (codec, width, height, `fps` as a fraction string like `30000/1001`, `frame_rate()` → `Fraction`),
`AudioInfo`, `MediaManifest` (path, `fingerprint`, container, duration, video, audio streams, `has_audio`). Written to
`metadata/manifest.json` by `create`.

#### `domain/timeline.py` — the canonical timeline (renderer-independent)
* Events: `PauseSource(at, duration)`, `Commentary(at, offset, duration, audio, script)`, `SoundEffect(at, offset, intent)`.
  `SoundIntent` enum: impact, pop, transition, emphasis, surprise, comedic, notification, whoosh.
* **`at` is always SOURCE time.** Output time is derived: each pause pushes later material back. `PLAY_SOURCE`/`RESUME_SOURCE`
  are deliberately *not* stored (they are fully determined by the pauses).
* `Timeline._check_structure` enforces: events sorted by `at`; no two pauses at the same time; every COMMENTARY/SFX sits inside
  a pause at the same `at`; `offset + duration` fits inside the pause; commentary clips in one pause do not overlap.
* `COMMENTARY.audio` must be a safe project-relative path (`paths.safe_relative_path`).
* `Timeline.content_hash()` feeds the render cache key. `load_timeline(path)` gives readable validation errors.

#### `domain/transcript.py`
`Word`, `Segment`, `Transcript` (ordering validated; `check_within(media_duration)` rejects timestamps beyond the media;
`word_count`). Written to `transcript/transcript.json`.

#### `domain/analysis.py` — chunks, global understanding, arguments, angles
* `ReactionType` (explain, clarify, correct, challenge, contextualize, reveal, react, emphasize, joke, agree, connect,
  question) — used to pick sound effects.
* `Chunk` (id `chunk_0007`, start/end, text, `word_count`, `snap_at`) and `ChunksFile`. **`snap_at`** is the source time
  just *after* the last word, inside the silence before the next chunk: where an interruption after that chunk belongs.
* `ArgumentDraft` / `ArgumentWindowOut` (LLM output), `ArgumentCluster` (repaired and persisted: id `arg_0003`, chunk ids,
  times, text, `kind` argument|explanation|story|demonstration|filler, `claim`, `analogy`, `structure`), `ArgumentsFile`
  (with `repairs` and `failed_windows`).
* `VideoUnderstanding` — the whole video, reasoned about ONCE, before any thought is generated: `overall_topic`, `main_thesis`,
  `major_arguments`, `claims`, `assumptions`, `comparisons`, `contradictions`, `uncertainties`, `controversial_claims`,
  `potential_misconceptions`, `missing_context`, `interesting_implications`, `examples`, `speaker_position`,
  `argument_progression`, `conclusions`. Every field defaults to empty — an empty answer is honest, not a failure.
  `UnderstandingFile` also records `words_seen` and `truncated` (the transcript was capped for a 7B context window).
* `AngleType` — 21 kinds of thought (hidden_assumption, alternative_interpretation, counterargument, contradiction, distinction,
  missing_context, consequence, implication, tradeoff, counterexample, real_world_example, thought_experiment, expert_insight,
  technical_explanation, correction, analogy_check, surprising_connection, framing, skeptical_challenge, agreement_with_reason, humor).
* `StressTest` — the model's private reasoning, written before any angle: premise, assumption, alternative, comparison,
  missing, consequence, expert_question (`alternative` and `expert_question` default to "nothing" so older files load).
* `CommentaryAngle` — **field order is deliberate**: `type`, then `angle`, then `why_interesting`, `value`, `novelty`,
  `confidence`, `after_chunk`. Its validators require `angle` to be a full sentence (≥ 6 words, not a category name) and
  `why_interesting` ≥ 3 words; because they raise *inside the parser*, `generate_structured` shows the error to the model and asks again.
* `ClusterAngles` (stress test + up to 4 angles; the LLM output for one argument), `AnglesFile`.

#### `domain/commentary.py` — selection, drafts, quality, attempts
* `Candidate` — a thought that survived selection: chunk/cluster ids, `source_timestamp`, reaction, category (angle type),
  `reason` (**the thought itself**), `why_interesting`, `stress_test`, scores, `rank_score`, `expected_seconds`, `target_words`, `max_words`.
* `Decision` — what happened to ONE thought: `status` selected|reserve|rejected, the **exact `rule`** (for example
  `selected.thought_earned_it`, `angle.too_vague(min 6 words)`, `angle.generic_phrase`, `angle.no_stated_gain`,
  `timing.min_first_at_seconds=3`, `spacing.min_gap_seconds=6`, `floor.min_rank_score=3`), the human `reason`, the
  `claim` it was about, its score. **There is no budget or cap rule: those concepts do not exist any more.**
* `SelectionFile` (stats, selected, reserve, skipped, decisions), `CommentaryStats` — **reporting only, not a ceiling**:
  `source_duration`, `planned_seconds`, `final_seconds` (measured, after TTS). Nothing is ever rejected because of it.
* `CommentaryDraft` (LLM output: skip, script, value_added), `CommentaryItem` (an accepted line, later with `audio`,
  `audio_duration`, `sample_rate`, `voice`).
* Quality: `RuleResult(id, detail, severity hard|soft)`, `QualityCheck` (the ten questions as booleans + `verdict`
  pass|warn|reject + score/confidence + `failures`), `JudgeOut` (the editor model's verdict), `CommentaryAttempt` (one try:
  text, quality, outcome accepted|accepted_with_warnings|rejected, reason), `CommentaryFile` (items, skipped, attempts).

### 5.4 `intelligence/` — the thinking

| File | One-line purpose |
|---|---|
| `chunking.py` | Transcript → chunks (sentence ends + pauses), with `snap_at` |
| `understanding.py` | ONE call: watch the whole video before reacting to any of it (topic, thesis, major arguments...) |
| `arguments.py` | LLM groups chunks into arguments; code repairs and merges tiny groups |
| `angles.py` | LLM stress-tests each argument (with the global understanding in view) and proposes thoughts |
| `planner.py` | Deterministic ranking + selection: single floor + spacing, NO ceiling, NO per-argument cap |
| `prompts.py` | All prompts, versioned |
| `commentary_gen.py` | Write each selected thought, check quality, rewrite with reasons, fall back to reserve |
| `quality.py` | Rule-based quality floor + merge of the editor model's verdict |
| `structured.py` | Untrusted JSON → validated models; schema flattening; retries; failure artifacts |
| `cache.py` | Per-item result cache (resume mid-stage) |
| `context.py` | How much surrounding transcript the model sees |
| `timeline_builder.py` | Voiced commentary → canonical timeline |

#### `intelligence/chunking.py`
`chunk_transcript(transcript, AnalysisConfig, media_duration) → ChunksFile`. Flattens words (or spreads a segment's words
evenly if the provider gave no word timestamps), splits into sentences (punctuation, or a ≥ 1.2 s gap), cuts run-ons at the
biggest pause, then groups sentences into chunks: a chunk ends when it reaches `chunk_target_words` (25), or reaches
`chunk_min_words` (8) and is followed by a pause ≥ `chunk_pause_seconds` (0.6), never exceeding `chunk_max_words` (60);
a short tail merges into the previous chunk. `snap_at = end + min(0.12, half the gap to the next chunk)`, clamped to the media
duration. **Honest note:** this finds *boundaries*, not ideas; meaning is added by the LLM stages. It is behind a simple
interface (Transcript in, ChunksFile out) so a smarter chunker can replace it. Raises `ProjectError` if there is no speech.

#### `intelligence/understanding.py`
`run_understanding(chunks, llm, config, cache, failure_dir) → UnderstandingFile`. Builds the transcript text from the chunks,
capped at `analysis.max_understanding_words` (900) words — a 7B model's context window cannot hold an arbitrarily long
transcript in one call, so longer videos are honestly flagged `truncated=True` (only the start was understood; a
hierarchical summarise-then-summarise pass for very long videos is future work, see section 15). ONE `generate_structured`
call produces a `VideoUnderstanding`; a failed/invalid reply degrades to an empty one (logged) rather than failing the run.
This result is threaded into `angles_messages` as a "you already watched this whole video once" context block, which is what
lets a thought reference an earlier point or recognise where an escalating argument is going.

#### `intelligence/arguments.py`
`run_arguments(chunks, llm, config, cache, failure_dir) → (clusters, repairs, failed_windows)`.
1. Windows of `argument_window_chunks` (10) chunks; each window is one LLM call (`prompts.arguments_messages`) whose reply is
   parsed as `ArgumentWindowOut`, cached by prompt hash.
2. `_partition` turns the model's groups into a **complete, ordered partition** of the window (ignores unknown ids, uses each
   group's first chunk as its start, attaches chunks before the first group to it, falls back to "the whole window is one
   argument" if the reply is unusable). Every fix is appended to `repairs`.
3. `_merge_small` merges any non-filler group smaller than `argument_min_words` (40) into its **smaller neighbour**, smallest
   group first (six similar sentences become three pairs, not one blob), combining claims/analogies. Fillers are never merged.
This is what stops sentence-by-sentence reactions: an escalating series of sentences becomes ONE argument.

#### `intelligence/angles.py`
`run_angles(clusters, chunks, llm, config, cache, failure_dir, understanding=None) → (ClusterAngles list, failed cluster ids)`.
For each non-filler argument: builds `prompts.angles_messages` with the argument's chunks, the claim/comparison, ~90 words of
earlier and ~50 words of later speech (`context.py`), *and* the `VideoUnderstanding` (as a "you already watched this whole
video once" context block); calls `generate_structured(ClusterAngles)`; forces `cluster_id` to the real id; drops duplicate
angles; blanks an `after_chunk` that is not inside the argument; logs the stress test and each angle with its rank.
An empty angle list is allowed (pure filler, or genuinely nothing to add); a `None` result marks the argument as failed
(logged, and the stage raises only if *every* argument failed).

#### `intelligence/planner.py` (deterministic; no LLM)
There is **no commentary-duration ceiling and no cap on comments per argument** here or anywhere. Commentary length is an
output of how many thoughts earned their place, never a percentage-of-source input.
* `rank_score(angle)` = `(2*value + novelty)/3`, minus `(5 - confidence) * 0.5` for factual types (skeptical_challenge,
  correction, counterexample, contradiction, counterargument) when confidence < 5. Range 0-10.
* `ANGLE_REACTION` maps each angle type to a `ReactionType` (which decides the sound effect). `EXPECTED_SECONDS` sizes each kind
  of thought (humor 5 s … thought_experiment/technical_explanation/analogy_check 12 s; most 10 s). `pause_seconds(speech)` =
  lead-in + speech + tail.
* `select_candidates(clusters, angles, chunks, cfg, duration) → SelectionFile` — the full algorithm is in section 6.4. There
  are exactly two structural limits: a single quality floor (`min_rank_score`) and spacing (`min_gap_seconds`) — nothing else.
* `log_selection` prints one block per thought: status, argument id, type, score, **exact rule**, reason, claim, angle.

#### `intelligence/prompts.py`
All prompt text and version constants: `ARGUMENTS_VERSION`, `ANGLES_VERSION`, `COMMENTARY_VERSION`, `JUDGE_VERSION`.
`DEFAULT_PERSONA` (an engineer-co-host who reacts to any topic; engineering is habits of mind, not a subject; software only
when it explains the point better; challenges without reflex). Builders: `arguments_messages`, `angles_messages` (co-host
framing, the stress test, "2 to 4 angles", angle types, a neutral JSON shape example), `commentary_messages` (the angle, the
model's own notes, the argument so far, what comes next, what was already said, style examples on other topics),
`judge_messages` (the editor), `rewrite_feedback` (the reasons a draft was rejected, shown to the model).
**Rules:** examples in prompts are deliberately about *other* topics (calculators, recipes, roads); a test asserts no
test-case wording (chess/stockfish) leaks into a system prompt. **Bump the version constant whenever you change a prompt.**

#### `intelligence/commentary_gen.py`
* `sanitize_script` — makes model text speakable (unwraps markdown emphasis, drops `[stage directions]` and `*laughs*`, emoji).
* `validate_script` — structural checks (empty, < 3 words, over `max_words`, narrator opener, URL, repeats the source's
  trigrams, repeated "as a programmer"); these become **hard** failures with rule id `structure`.
* `generate_commentary(selection, clusters, chunks, llm, config, cache, failure_dir) → (items, skipped, attempts)`. For each
  selected candidate: build the writer prompt → get a draft (cached) → sanitize → structural check → `check_quality` rules →
  if not rejected and `quality_check` is on, ask the **editor** (`judge`) → `merge_judgement` → accept / accept with warnings /
  reject. A rejected draft is rewritten (up to `max_retries`, the failed rules shown to the model). If a *selected* thought's
  draft cannot be salvaged, the **reserve** thought held for that exact spot (it lost only because it collided in time with a
  stronger pick, never because it was weak) is tried in its place. Every try is recorded as a `CommentaryAttempt`, and every
  rejection is logged with draft text, failed rule(s), score and confidence.
* A missing `value_added` never rejects a draft (it falls back to the angle's `why_interesting`).

#### `intelligence/quality.py`
The quality floor. **Hard** rules reject; **soft** rules only warn (verdict `warn`, accepted when `accept_with_warnings`).
* Hard: `too_short` (< 8 words), `narrator_opener`, `generic_narration` (≥ 2 narrator phrases, or 1 in a short/thoughtless
  comment), `explains_reference` (defines a named thing instead of making a point), `restates_source` (> 60% content-word
  or > 40% trigram overlap), `forced_expertise` (`forced_software`: software talk as the *opening move* or repeated ≥ 2 times
  on a topic whose source text is not itself technical), `structure` (from `validate_script`), `judge.score_floor`.
* Soft: `generic_phrase` (one narrator phrase in a long comment), `low_new_content`, `not_source_specific`,
  `no_developed_thought`, `essay_style`, and the editor's objections (`judge.*`).
* `check_quality` is content-word based (`content_words` strips stop-words and plural-s). The narrator phrases live in
  `GENERIC_PATTERNS`; `SOFTWARE_STRONG` / `SOFTWARE_BROAD` are the term lists behind `forced_software`.
* `merge_judgement(rules, judge, min_score, reject_below)` folds the editor's booleans and 0-10 score in: objections are soft;
  a score below `reject_below` (default 2) is hard; below `min_score` (default 4) is a soft warning.

#### `intelligence/structured.py`
`generate_structured(llm, model_cls, messages, max_tokens, temperature, max_retries, failure_dir, tag) → model | None`:
generate → strip code fences / find the JSON → `model_validate` → on failure, append the raw reply and the validation error to
the conversation and ask again → after `max_retries`, write `logs/llm_failures/<tag>.json` (messages + every attempt) and
return `None`. `inline_schema` flattens a pydantic JSON schema (resolves `$ref`, keeps only `type, properties, required,
items, enum, anyOf, const, minItems, maxItems`) for llama.cpp's grammar-constrained decoding. **String `minLength/maxLength`
are deliberately not passed to the grammar** (see gotcha 2 in section 14). Raw replies are logged at DEBUG (`-v`).

#### `intelligence/cache.py`
`cache_key(*parts)` (SHA-256 of a JSON dump) and `ItemCache(dir).get/put` (atomic write via `.partial` + `os.replace`; a corrupt
file is a miss). Keys include the prompt text/version, model fingerprint, temperature and limits, so changing any of them
recomputes. Lives at `analysis/llm_cache/`; `--force` deletes it.

#### `intelligence/context.py`
`text_before(chunks, first, max_words=90)` and `text_after(chunks, last, max_words=50)`: whole chunks of surrounding speech.
The **reasoning context is larger than the interruption point** — a core requirement.

#### `intelligence/timeline_builder.py`
`build_timeline(items, cfg, available_sounds)`: for each voiced item in time order emits `PauseSource(at, duration)` where
duration = lead-in + **measured** audio (rounded up to the millisecond) + tail; an optional `SoundEffect` (only if the reaction
maps to an intent and that sound file exists); and `Commentary(offset=lead_in, duration=measured, audio=<project-relative>)`.
Raises if an item has no synthesised audio. The result is validated by `Timeline` itself.

### 5.5 `providers/` — the only place vendor libraries live

Each provider is a small adapter behind a `Protocol` (`providers/base.py`): a `fingerprint` property (a string that changes
when the model/settings change; it goes into cache keys and stage hashes), the work method, and `close()`. Vendor imports
happen **lazily inside `_load()`**, so importing the package never needs the AI libraries, and a missing package produces a
`ProviderError` with the exact `pip install` command.

#### `providers/base.py`
`TTSResult(path, duration, sample_rate)`, the three Protocols (`TranscriptionProvider.transcribe(audio_path) → Transcript`,
`LLMProvider.generate(messages, *, schema, max_tokens, temperature) → str`, `TTSProvider.synthesize(text, out_path) →
TTSResult`), `loaded(factory)` (create → yield → **always** `close()`), and `Providers(transcriber, llm, tts)` — a frozen
dataclass of *factories* so nothing is created or loaded unless a stage needs it.

#### `providers/factory.py`
`default_providers(config)` builds the real providers. `_voice_arg(config)` keeps a built-in voice name (`alba`) or an
`hf://` URL as a string and turns anything file-like (`.wav`, `.safetensors`, a path) into an absolute `Path`.
Constructing the LLM provider calls `config.llm_model_path()`, so an unset `llm.model_path` fails early with a clear message.

#### `providers/whisper_provider.py` — faster-whisper (API checked against 1.2.1)
`WhisperModel(model, device, compute_type, cpu_threads)`; `transcribe()` calls the library with `word_timestamps=True`,
`vad_filter`, `beam_size`, `language`, `condition_on_previous_text=False` (less looping/hallucination), consumes the segment
generator (**the real work happens while iterating**), converts to `Transcript`, and logs progress every 60 s of audio.
Load/download failures become `ProviderError` explaining the first-use download. Default: model `small`, `int8`, CPU.

#### `providers/llama_provider.py` — llama-cpp-python (API checked against 0.3.35)
`Llama(model_path, n_ctx, n_batch, n_threads, n_gpu_layers, seed, use_mmap=True, use_mlock=False, verbose=False)`.
`n_threads=0` means half the logical CPUs. `generate()` uses `create_chat_completion(..., response_format={"type": "json_object",
"schema": schema})`, i.e. **grammar-constrained JSON**. The chat template comes from the GGUF metadata (Qwen 2.5 ships ChatML).
Errors: a prompt that exceeds the context window becomes a `ProviderError` telling you which settings to change; an
"access violation" gets a hint that llama.cpp rejected the grammar. `fingerprint` = file name + size + mtime + `n_ctx` + seed
(for a **split GGUF** like `...-00001-of-00002.gguf`, only the first shard is fingerprinted; llama.cpp finds the rest).
**Windows gotcha:** with `verbose=False` the library swaps stdout/stderr file descriptors during model load (see gotcha 1).

#### `providers/pocket_provider.py` — Pocket TTS by Kyutai (API checked against 3.1.0)
`TTSModel.load_model(language=...)`, then **once** `model.get_state_for_audio_prompt(voice)` (slow; reused for every line),
then `model.generate_audio(state, text)` → tensor `[channels, samples]`, `model.sample_rate`. Audio is written as float32 WAV via
`scipy.io.wavfile` (scipy is a dependency of pocket-tts) to `<name>.partial.wav` then atomically renamed. **Pocket TTS cannot
render silence from text**, so all pacing lives in the timeline (lead-in / tail seconds). The returned duration is
`samples / sample_rate`; the pipeline additionally re-measures with ffprobe, the same way the renderer does.

### 5.6 `media/` — everything that touches media files and external tools

| File | Purpose |
|---|---|
| `tools.py` | `run_tool(argv, timeout)` — **the only place external programs start**. argv is always a list, `shell=False`, every argument must be a `str` without NUL bytes, UTF-8 with `errors="replace"`; failures raise `ToolError` with the stderr tail; a missing executable says how to set `tools.ffmpeg`. |
| `probe.py` | `fingerprint_file` (size + mtime + hash of the first/last MiB: a cache key, **not** a security hash), `probe_media` → `MediaManifest` via ffprobe JSON (`manifest_from_ffprobe` is the pure, unit-testable parsing step), `probe_audio` → `AudioFileInfo(duration, sample_rate)`, `probe_audio_duration`. |
| `audio.py` | `extract_audio_16k` — first audio stream → 16 kHz mono PCM WAV (what speech models want), written to `.partial.wav` then renamed. |
| `sources.py` | `SourceProvider` Protocol; `LocalFileProvider` uses a local file **in place** (no copy, no symlink: symlinks need admin rights on Windows); `acquire_source`. URLs (YouTube, TikTok, Instagram) are recognised and rejected with a clear "not implemented yet" message. **Adding a URL provider = add a class to `PROVIDERS`; nothing else changes** — the intelligence layer never knows where a video came from. |

### 5.7 `render/` — timeline → video (no AI in here)

Data flow: `Timeline` + `MediaManifest` + `RenderProfile` → `plan.build_plan` → `RenderPlan` → `ffmpeg.*_cmd` builders → `execute.execute_plan`
→ `validate.validate_output`.

#### `render/plan.py` — pure planning (no ffmpeg, no disk)
* **Frame-exact:** every cut is an integer *output frame*; times are `Fraction`s; audio boundaries are derived from cumulative
  frame positions (`sample_at(frame) = round_half_up(frame * sample_rate / fps)`), so audio and video have the same length to the
  sample however many pauses there are. The function asserts the segment sums.
* **Pause semantics:** a pause at source time `t` (frame `k = round(t * fps)`) lets frames `< k` play, then **freezes on frame
  `k-1`** (the last frame the viewer actually saw), then resumes at frame `k`. No frame is skipped or repeated.
* Seeks use a **half-frame-safe** offset so rounding can never pick a neighbouring frame.
* Validations: pause past the end of the source, a pause shorter than one frame, two pauses on the same frame, commentary whose
  declared duration differs from the real file by more than `DURATION_TOLERANCE_S` (0.05 s), commentary that does not fit its pause.
* Types: `VideoSegment(kind source|freeze, frames, seek, out_start_frame)`, `AudioSegment(kind source|silence, samples, seek)`,
  `Overlay(kind commentary|sfx, path, start_sample, gain, duration)`, `RenderPlan` (fps, sample rate, size, segments, overlays,
  `total_frames`, `total_samples`, `notes`, `duration`, `summary()`). `required_audio_files` lists every audio file to measure first.

#### `render/ffmpeg.py` — plan → argv lists (pure)
`source_segment_cmd`, `freeze_segment_cmd`, `concat_video_cmd` (+ `concat_list_text`), `audio_mix_cmd`, `mux_cmd`, and helpers
`fit_filter(profile)` (scale/crop/pad into the profile frame, always `yuv420p`, SAR 1; `cover` crops around the focal point,
`contain` adds bars) and `fmt_seconds` (floors to the microsecond, never rounds *up* past a frame). Video is rendered as small
**segments** (one ffmpeg call each) joined with the concat demuxer in stream-copy mode; audio is assembled **sample-exactly in one
streaming pass** (exact-length source/silence pieces, then commentary and SFX mixed on top). Only validated numbers and paths
reach these builders; `tests/test_ffmpeg_argv.py` checks that hostile text cannot alter a command.

#### `render/execute.py` — the only place render side effects live
`execute_plan(plan, source, manifest, profile, render, ffmpeg, work_dir, output)`: encodes each video segment to
`render/work/<profile>/v####_<key>.mp4` where `_segment_key` hashes kind, frames, seek, profile, encoder settings and the source
fingerprint — so **changing one pause re-encodes only the affected segment** and an interrupted render resumes. Stale segments are
removed; writes go to `.partial` files then are renamed; then join video, build audio, mux. Returns `ExecutionStats(segments_encoded,
segments_reused, seconds)`.

#### `render/validate.py`
`validate_output(path, plan, profile, ffprobe) → list[Check]`: file exists and is non-empty, ffprobe can read it, dimensions,
frame rate, **frame count == `plan.total_frames`**, audio format, duration within tolerance. `render_project` fails the run if any check fails.

### 5.8 `storage/` and `pipeline/`

#### `storage/workspace.py`
`Workspace(root)`: project layout `source/ audio/ transcript/ analysis/ commentary/ timeline/ assets/ captions/ render/ logs/ metadata/`
plus `project.db`. (`assets/` and `captions/` are reserved for future features.) `Workspace.create(parent, name)` picks a free
slugified directory name (`name`, `name-2`, ...); `Workspace.open(root)` requires `project.db`; properties `db_path`,
`manifest_path`, `timeline_path`, `render_dir`, `log_path`; `relative(path)` → POSIX project-relative string.

#### `storage/db.py`
SQLite via `ProjectDB(path)` (context manager). Tables: `meta`, `project(name, source_ref, created_at)`, `stages(name PK, status,
input_hash, started_at, finished_at, error)`, `artifacts(stage, kind, path, size_bytes, created_at)`. Methods: `begin_stage`,
`finish_stage`, `fail_stage`, `get_stage`, `list_stages`, `record_artifact`, `list_artifacts`. **Only metadata lives here; media
and JSON artifacts stay on disk.** `commentary status <project>` prints it.

#### `pipeline/checkpoint.py`
`run_stage(db, name, input_hash, action, force=False, outputs_exist=lambda: True) → StageOutcome("ran"|"cached")`.
A stage is skipped when its record is `done`, the recorded `input_hash` equals the new one, and its outputs still exist. Otherwise it
begins, runs, and is marked done; **any exception marks it failed and is re-raised (nothing is swallowed)**, and a later run retries it.

### 5.9 Root files

* `pyproject.toml` — setuptools package, deps `pydantic>=2.5`, `PyYAML>=6`, `click>=8`; extra `ai` (`faster-whisper`, `pocket-tts`),
  extra `dev` (`pytest`, `numpy`, `scipy`); console script `commentary`; pytest `pythonpath=["src"]` and marker `media`.
* `requirements.txt` — the install used in practice: extra index for llama.cpp CPU wheels, the libraries, and `-e .`.
* `config.example.yaml` — every setting with comments (section 9). `commentary.dev.yaml` — small Whisper + first 8 chunks.
* `examples/timeline.example.json` — a hand-written timeline; `tests/test_examples.py` asserts it stays valid.
* `assets/PUT_SOUNDS_HERE.txt` — where optional sound-effect files go; none are bundled.
* `README.md` — user documentation.

### 5.10 `tests/` (map)

| File | What it covers |
|---|---|
| `conftest.py`, `helpers.py` | `make_config(tmp_path, sfx=..., extra=...)` (test profiles + optional SFX); synthetic media (`make_rgb_source`: red/green/blue thirds with a 440 Hz tone), pixel/frequency measurement (`pixel_at_frame`, `dominant_colour`, `dominant_freq`, `read_audio`), `write_tone` |
| `fakes.py` | `FakeTranscriber`, `ScriptedLLM` (answers by reading the schema: arguments / angles / write / judge), `FakeTTS`, `make_transcript`, `ang()`, `providers()` |
| `test_config.py`, `test_config_migration.py` | config validation; **the example config equals the code defaults**; `doctor` lists overrides; renamed/removed keys (including the old ceiling/cap ones) are ignored with a warning; new defaults |
| `test_timeline.py`, `test_plan.py`, `test_ffmpeg_argv.py` | timeline schema/safety; frame-exact planning (pure); argv builders and injection safety |
| `test_render_e2e.py` | **real ffmpeg renders**: freeze/resume/audio land exactly where the timeline says, 9:16 from the same timeline, the validator catches a wrong output, a second render is cached and a change re-encodes only what changed, the source is never modified, a changed source is refused, silent sources, frame-exact 29.97 fps, bad timelines fail before ffmpeg, an ffmpeg failure is recorded and resumable, the render manifest, CLI create/dry-run/render |
| `test_state.py`, `test_tools_and_probe.py` | SQLite state/checkpoints; safe subprocess runner; probe parsing |
| `test_transcript_chunking.py` | chunk boundaries, `snap_at`, run-ons, missing word timestamps, silence error |
| `test_structured.py` | schema flattening (no string length bounds!), retries with the error shown, failure artifacts |
| `test_arguments.py`, `test_angles.py` | grouping repair/merge; whole-argument prompts, no test-case leakage into prompts, caching, failures |
| `test_planner.py` | ranking, spacing (the only real limit), decisions/rules, reserve, a regression guard that the ceiling/cap fields do not exist |
| `test_quality.py`, `test_commentary_validation.py` | your bad/good examples vs the rules; sanitizer; structural checks; editor merge |
| `test_creator_philosophy.py` | any-topic reactions (biology, brain, economics, hacking, history, space, software), multiple comments per argument, forced software rejected, warnings vs hard failures, rejection logging |
| `test_elon_regression.py` | the Elon/Stockfish clip: one escalating argument, one prompt with the whole argument, narration rejected with reasons |
| `test_pipeline_fakes.py` | **the whole pipeline** with fake models and real ffmpeg: caching, crash-resume, malformed output, silence, NO ceiling even with long measured audio, reserve fallback for a failed spot, TTS failure/resume, CLI, logs, debug report, one-model-at-a-time |
| `test_providers.py` | adapters against fake vendor modules; kwargs checked against the real signatures |
| `test_cli_output.py` | a finished job never crashes because printing failed (Windows error 6) |
| `test_timeline_builder.py`, `test_examples.py` | builder output is accepted by the renderer's planner; the example timeline loads |
| `fixtures/*.txt` | topic transcripts for `commentary eval` and tests: biology_detox, brain_computation, economics_money, elon_stockfish, hacking_file, history_rome, space_sound |

---

## 6. Deep dive: the commentary intelligence

### 6.1 The idea in one paragraph

A human co-host does not discover a video one sentence at a time. They watch the whole thing, form a mental model of it
(what is this about, what is really being argued, where might it be wrong), and only then react — sometimes to the first
thing said, sometimes only once they know where an argument is going, sometimes referencing something from ten minutes
ago. The pipeline mirrors that: **understand the whole video once → group chunks into arguments → stress-test each
argument (with the global understanding in view) → list thoughts → rank and select in code → write each as a spoken
thought → check it → voice it.** The model never decides timing or how many thoughts are "enough"; code does, and code
imposes **no commentary-duration ceiling and no cap on comments per argument** — length and count are outputs of how
much the commentator genuinely has to say, never a percentage-of-source input. The interruption is the product, so the
bar for *attempting* a thought is low (the model is asked for candidates, not asked to justify each one against a
threshold) and the checks after writing reject only clear failures ("mediocre beats nothing"); the bar for *what counts
as a failure* is high and explicit. Zero comments is meant to be a **high bar** — it happens only when nothing clears
the single quality floor, not as the default outcome of an aggressive filter.

### 6.2 Worked example

Source (37 s): "Software engineering, we already have a situation where AI is better than at least 90% of humans at writing
software. 90% of professional software engineers... better than 99%... no way to compete. It'll get to what I call stockfish level.
So stockfish. So stockfish is the chess program."

1. **chunk** → 4 chunks (28, 28, 8, 8 words) with `snap_at` 11.92, 23.72, 27.52, 31.92 s.
2. **understanding** → ONE call over the whole transcript: `overall_topic` "AI and software engineering", `main_thesis` "AI
   will soon outperform almost all human software engineers", `major_arguments` ["already better than 90%", "heading to
   99%", "will reach 'Stockfish level'"], `comparisons` ["AI replacing engineers is like Stockfish dominating chess"]. This
   is computed once per video and handed to every argument's angle-generation call afterward.
3. **arguments** → the model returns one group of all four chunks: *claim* "AI will eventually outperform almost all human
   software engineers", *comparison* "AI will reach stockfish level". (If the model had returned four singletons,
   `_merge_small` would rebuild one argument and record the repair.)
4. **angles** → one call with the whole argument *and* the global understanding ("you have already watched this whole video
   once..."). The stress test asks premise / assumption / alternative / comparison / missing / consequence / expert_question;
   then several thoughts, e.g. an `analogy_check` ("does chess, a game with fixed rules, resemble engineering, where deciding
   what to build is half the job?"), a `distinction` ("what does *better* mean: writing code or engineering?"), a `tradeoff`.
   Each carries `value`, `novelty`, `confidence`, and optionally an `after_chunk` (where the point lands).
5. **select** → ranks (`(2*value + novelty)/3`), maps each to its interruption point, checks the single floor and spacing
   only (no budget, no cap), records a `Decision` with the exact rule for every thought.
6. **commentary** → writes each selected thought (about 26-31 words at 2.6 words/s), runs the rules and the editor;
   rejected drafts are rewritten with the reasons; every attempt is stored.
7. **tts → timeline** → measured audio decides each pause length.

### 6.3 What the 7B model does wrong, and the countermeasure (each was observed)

| Observed failure | Countermeasure | Where |
|---|---|---|
| Reacted sentence by sentence ("That's a bold claim", "Stockfish is a chess engine") | Group into arguments; reason over the whole argument; merge groups < 40 words | `arguments.py`, `angles.py` |
| Discovered the video one window at a time, so a thought could never reference an earlier point or an escalation | A global understanding pass runs ONCE, before any thought is generated, and is threaded into every angle-generation call | `understanding.py`, `prompts.angles_messages` |
| Wrote the category name into the `angle` field (`"angle": "hidden_assumption"`) | `type` field first; validators require a ≥ 6-word sentence and feed the error back; the prompt shows a JSON shape example; `llm.max_retries` = 2 | `domain/analysis.CommentaryAngle`, `prompts.py`, `structured.py` |
| Copied one answer to every chunk of a multi-chunk window | One call per argument, not per chunk | `angles.py` |
| llama.cpp rejected the JSON grammar (`maxLength: 1200` expanded into ~1,600 nested rules) then crashed with an access violation | Never pass string length bounds to the grammar; validate lengths after generation | `structured._KEEP` + regression test |
| Generic narration ("we need more evidence") | Narrator-phrase rules (hard when ≥ 2, or 1 in a short comment), the editor call, rewrite with reasons; generic **thoughts** are rejected before writing | `quality.py`, `planner.py` |
| Explained a reference instead of examining it | `explains_reference` rule + prompt guidance ("only if the explanation IS the thought") | `quality.py`, `prompts.py` |
| Dragged software into unrelated topics | Persona says engineering is habits of mind; `forced_expertise` rule (software as the opening move or ≥ 2 software terms on a non-technical source); `SOFTWARE_BROAD` on-topic check | `prompts.py`, `quality.forced_software` |
| Confidently wrong factual "corrections" | `confidence` field; rank penalty for factual types with confidence < 5 | `planner.rank_score` |
| A percentage-of-source ceiling and a per-argument cap made "zero interruptions" easy to reach on videos that clearly earned commentary | **Removed entirely** — there is no ceiling and no cap anywhere in the code; the only limits are a single low floor and spacing | `config.py`, `planner.py` |
| Over-strict quality proxy rejected good, general reactions | Only clear failures are **hard**; proxies such as "shares ≥ 2 words with the source" are **soft** warnings | `quality.py` |

### 6.4 The selection algorithm (`planner.select_candidates`) — exactly

Inputs: arguments, their thoughts (angles), chunks, `CommentaryConfig`, source duration. **There is no budget, ratio, or
per-argument cap anywhere in this function.**
1. Each thought gets `rank = rank_score(angle)` and an **interruption point**: the chunk named by `after_chunk` if it is
   inside the argument, else the argument's last chunk. The time is that chunk's `snap_at`.
2. **Structural rejections** (rule id in the decision, checked for every thought regardless of how many others exist):
   `angle.too_vague(min 6 words)`, `angle.generic_phrase` (the thought itself is narrator-speak), `angle.no_stated_gain`
   (`why_interesting` < 3 words), `timing.min_first_at_seconds=3` (before 3 s), `floor.min_rank_score=3` (below the single
   quality floor).
3. Sort everything that survives by rank descending (ties: argument order).
4. **Placement:** walk the sorted list; for each thought, if no already-chosen thought sits within `min_gap_seconds` (6 s)
   of it, select it (`selected.thought_earned_it`); otherwise it becomes `reserve` (`spacing.min_gap_seconds=6`) — a
   fallback for that exact spot, not a rejection. **There is no cap on how many are selected this way**: a video with
   twelve well-spaced thoughts above the floor gets twelve comments; one with none gets none.
Output: `SelectionFile(stats, selected (time-ordered), reserve, skipped, decisions)`. `log_selection` prints every decision
with its claim, score, exact rule and reason. `stats` (`CommentaryStats`) reports `source_duration`/`planned_seconds`/
`final_seconds` for information only — nothing is ever rejected because of it.

### 6.5 Writing and quality (`commentary_gen.generate_commentary`)

For each selected candidate (time order) → build the writer prompt (thought, the model's own stress-test notes, the argument up
to the pause, what comes next, the last 3 accepted comments to avoid repeats) → draft (cached; up to `llm.max_retries` for
invalid JSON) → `sanitize_script` → `validate_script` (structural) → `check_quality` (rules) → editor call if not already
rejected → `merge_judgement`. Verdicts:

| Verdict | Meaning | What happens |
|---|---|---|
| `pass` | no rule fired | accepted |
| `warn` | only soft rules fired | accepted with warnings when `accept_with_warnings` (default true), else treated as rejected |
| `reject` | a hard rule fired (or the editor scored below `judge_reject_below`) | rewritten up to `commentary.max_retries` (2) with the failed rules shown; then dropped |

A draft the model declines to write (`skip: true`) or an invalid reply is recorded and the next candidate proceeds. If a
*selected* thought's draft cannot be salvaged, the **reserve** thought held for that exact spot (it lost the spot only
because it collided with a stronger one, never because it was weak) is tried in its place — so a spot is not abandoned
just because the first attempt failed. This is a targeted fallback per spot, not a mechanism trying to hit any minimum
count. After the stage, `[SUMMARY]` lines count discarded content by exact rule.

### 6.6 Timing math (no ceiling)

* Estimated cost of a thought while planning = `lead_in (0.35) + expected_seconds + tail (0.30)`; `expected_seconds` comes
  from the angle type (10 s typical, 5 s for humor, 12 s for a fully developed technical/analogy/thought-experiment point).
* Word targets: `target_words = round(expected_seconds * 2.6)` (min 6); `max_words = round(target * 1.5)`.
* After TTS, the **measured** duration replaces the estimate in `CommentaryStats.final_seconds` — reported, never enforced.
* Timeline: `PAUSE_SOURCE.duration = ceil_ms(lead_in + ceil_ms(measured) + tail)`; the commentary starts `lead_in` seconds
  after the freeze (room for the sound effect); commentary duration is rounded **up** so it can never exceed its pause.
* A 37 s clip with two well-spaced 10 s thoughts gets a ~21 s edited pause total; a video with twelve such thoughts gets
  twelve — there is no total this is checked against.

## 7. Deep dive: rendering

1. `services.render_project` loads and validates the timeline, measures every audio file (ffprobe), and calls `plan.build_plan`.
2. The plan alternates **source** and **freeze** video segments and matching audio segments (**source audio** or **silence**), with **overlays** (commentary and sound
   effects) positioned by sample offset inside each pause. For a timeline with two pauses: three source segments and two freeze segments.
3. `execute.execute_plan`: each video segment is one ffmpeg call (cached by `_segment_key`); segments are concatenated (stream copy); the audio track is built in one
   streaming pass; video and audio are muxed; every write goes to a `.partial` file first.
4. `validate.validate_output` checks dimensions, fps, **exact frame count**, audio format and duration. Failure raises `RenderError` and the stage is recorded as failed.
5. The result is `render/<profile>.mp4` and `render/<profile>.render_manifest.json` (plan summary, stats, checks) for debugging.

Profiles are data (`RenderProfile`): `youtube_16_9` (1920x1080, `contain`), `shorts_9_16` (1080x1920, `cover`), `square_1_1` (1080x1080, `cover`), plus your own under `profiles:`.
`contain` letterboxes; `cover` fills and crops around `focal_x/focal_y`. **The default profile is 16:9 — use `--profile shorts_9_16` for vertical sources.** Resolution and aspect ratio
never appear in the timeline.

Why segments + concat + one audio pass: memory stays flat on long videos, an interrupted render resumes, and one changed pause re-encodes only one segment.

---

## 8. Deep dive: state, checkpoints and caches

Two layers of caching make a 40-minute CPU pipeline resumable.

**Layer 1 — stage checkpoints** (`run_stage`, SQLite `stages`): a stage is skipped if `done`, its `input_hash` is unchanged and its output file exists. Hash inputs:

| Stage | Output | Hash covers |
|---|---|---|
| `ingest` | `metadata/manifest.json` | source fingerprint |
| `extract_audio` | `audio/audio_16k.wav` | source fingerprint |
| `transcribe` | `transcript/transcript.json` | source fingerprint, STT `fingerprint` |
| `chunk` | `analysis/chunks.json` | transcript SHA, chunker name, chunk size params, media duration |
| `arguments` | `analysis/arguments.json` | chunks SHA, `max_chunks`, argument window/min words, `context_chunks`, `max_tokens_arguments`, `ARGUMENTS_VERSION`, LLM fingerprint, temperature |
| `angles` | `analysis/angles.json` | chunks SHA, arguments SHA, `max_tokens_angles`, `ANGLES_VERSION`, LLM fingerprint, temperature, persona |
| `select` | `commentary/selection.json` | angles/arguments/chunks SHA, **all** `commentary` config except persona, duration |
| `commentary` | `commentary/commentary.json` | selection/arguments/chunks SHA, `COMMENTARY_VERSION`, `JUDGE_VERSION`, LLM fingerprint, temperature, persona, all `commentary` config, `llm.max_retries` |
| `tts` | `commentary/*.wav`, `voiced.json` | commentary SHA, TTS fingerprint, lead-in/tail |
| `timeline` | `timeline/timeline.json` | voiced SHA, lead-in/tail, reaction→sound map, which sound files exist |
| `render:<profile>` | `render/<profile>.mp4` | timeline hash, profile, render + sfx config, source fingerprint, audio-file fingerprints |

**Layer 2 — item cache** (`analysis/llm_cache/<key>.json`): each individual LLM answer (an argument window, one argument's angles, one writer draft, one editor verdict) is stored under a hash of
the prompt messages + LLM fingerprint + temperature + limits. If a stage re-runs, answers whose inputs did not change are read from disk with **zero model calls**.

Consequences (all tested):
* Tighten a threshold → `select` re-runs, `angles` stays cached, no new model calls if the chosen prompts are identical.
* Swap the model file → `arguments`, `angles`, `commentary` re-run; transcription and chunking stay cached.
* Crash in the middle of `arguments` → the next run resumes at the first unfinished window.
* Change a prompt → bump its version constant (the messages change anyway, but the constant also invalidates the stage hash).
* `--force` re-runs the command's stages **and deletes the item cache**.
* Voice files are named `commentary_NNN_<hash8>.wav`; a TTS failure keeps finished lines and the next run voices only the missing one.

Atomic writes: JSON artifacts and audio go to `*.partial` then `os.replace`. Failed stages are recorded with the error text and retried next run.

---

## 9. Configuration reference

Relative paths resolve against the config file's folder. Unknown keys are errors. Defaults below are the code defaults.

**`project`**: `output_directory` (`./projects`). **`tools`**: `ffmpeg`, `ffprobe` (`ffmpeg`, `ffprobe`; set full paths if not on PATH).

**`render`**: `profile` (`youtube_16_9`), `preset` (`veryfast`), `crf` (20), `audio_bitrate` (`192k`), `audio_sample_rate` (48000), `audio_channels` (2), `ffmpeg_threads` (0 = ffmpeg decides).
**`profiles.<name>`**: `width`, `height`, `fps` (`30`, or a fraction like `30000/1001`), `fit` (`contain`|`cover`), `focal_x`, `focal_y` (0-1).
**`sound_effects`**: `enabled` (true), `volume` (0.6), `assets` (`{intent: path}`; none bundled).

**`transcription`**: `model` (`small`; a size name downloaded on first use, or a local folder), `device` (`cpu`), `compute_type` (`int8`), `language` (null = detect), `cpu_threads` (0), `beam_size` (1), `vad_filter` (true).

**`llm`**: `model_path` (required for analyze/generate), `n_ctx` (4096), `n_threads` (0 = half the logical CPUs), `n_batch` (256), `n_gpu_layers` (0 = CPU only), `temperature` (0.3), `seed` (7), `max_retries` (2: re-asks after invalid/malformed output, with the error shown).

**`tts`**: `voice` (`alba`; a built-in name, an `hf://` URL, or a path to a `.wav`/`.safetensors`), `language` (null = English).

**`analysis`**: `max_chunks` (null = whole video; set ~8 for fast tests), `chunk_min_words` (8), `chunk_target_words` (25), `chunk_max_words` (60), `chunk_pause_seconds` (0.6),
`context_chunks` (1), `argument_window_chunks` (10), `argument_min_words` (40), `max_tokens_arguments` (800), `max_tokens_angles` (1200),
`max_understanding_words` (900: transcript words fed to the ONE global-understanding call — a 7B context-window limit; longer
videos are honestly flagged `truncated`), `max_tokens_understanding` (900).

**`commentary`** — **there is no duration ceiling and no per-argument cap here or anywhere in the code**; commentary length
and count are outputs of how many thoughts earn their place, never inputs:

| Key | Default | Meaning |
|---|---|---|
| `min_rank_score` | 3.0 | the ONLY threshold: a thought below this is not worth writing (deliberately low — "zero is a high bar") |
| `min_gap_seconds` | 6.0 | spacing between comments (source time) — the only other structural limit |
| `min_first_at_seconds` | 3.0 | no comment before this |
| `words_per_second` | 2.6 | speaking-rate estimate for sizing scripts (real length is measured) |
| `lead_in_seconds` / `tail_seconds` | 0.35 / 0.30 | freeze → voice start (room for the sound effect); voice end → resume |
| `max_retries` | 2 | rewrites of a rejected draft |
| `quality_check` | true | ask the model to act as a strict editor on each draft that passes the rules |
| `min_quality_score` | 4 | editor score below this is a soft warning |
| `judge_reject_below` | 2 | editor score below this rejects the draft |
| `accept_with_warnings` | true | use drafts with only soft weaknesses (`false` = strict mode: warnings reject) |
| `min_new_word_ratio` | 0.4 | share of the comment's content words that must not come from the source (soft) |
| `persona` | null | replace the built-in co-host persona with your own text |
| `reaction_sounds` | react/challenge/correct→impact; reveal/emphasize→emphasis; joke→comedic; question→pop | reaction → sound intent (only intents with a configured file play) |

---

## 10. Artifact reference (what is on disk)

```
projects/<name>/
├── project.db                        SQLite: stages, artifacts, project
├── metadata/manifest.json            MediaManifest (ffprobe facts + fingerprint)
├── audio/audio_16k.wav               16 kHz mono extraction for Whisper
├── transcript/transcript.json        Transcript (segments + words + probabilities)
├── analysis/
│   ├── chunks.json                   ChunksFile: chunks with start/end/snap_at
│   ├── understanding.json            UnderstandingFile: topic, thesis, major arguments, claims... (formed ONCE, before any thought)
│   ├── arguments.json                ArgumentsFile: clusters (+ repairs, failed_windows)
│   ├── angles.json                   AnglesFile: per argument stress test + thoughts
│   └── llm_cache/<key>.json          item cache (delete to force recomputation)
├── commentary/
│   ├── selection.json                SelectionFile: stats (reporting only, NO ceiling), selected, reserve, decisions (EVERY thought + exact rule + reason)
│   ├── commentary.json               CommentaryFile: items, skipped, attempts (all drafts + quality verdicts)
│   ├── voiced.json                   CommentaryFile after TTS with measured durations (nothing is dropped for exceeding a total: there is none)
│   └── commentary_NNN_<hash8>.wav    the voice lines
├── timeline/timeline.json            the canonical Timeline (also hand-writable)
├── render/
│   ├── <profile>.mp4                 the output
│   ├── <profile>.render_manifest.json plan summary, stats, validation checks
│   └── work/<profile>/…              cached video segments, concat list, audio.wav
└── logs/
    ├── commentary.log                full DEBUG log of the runs
    └── llm_failures/<tag>.json       any model reply that could not be used: prompt + every attempt + error
```

`commentary debug <project>` renders most of this as a readable report; `commentary status <project>` lists stages and artifacts.

---

## 11. Testing guide

**Philosophy.** Test *behaviour and properties*, not wording. AI is replaced by scripted fakes so the whole pipeline is deterministic; rendering is tested with **real
ffmpeg** on tiny synthetic videos (red 0-2 s, green 2-4 s, blue 4-6 s, 440 Hz tone) and measured (pixel colours at frames, dominant audio frequency in a time window).
Tests that need ffmpeg carry `pytestmark = pytest.mark.media`; run `pytest -m "not media"` for pure unit tests.

**Fakes (`tests/fakes.py`).**
* `ScriptedLLM(angles=..., scripts=..., groups=..., claim=..., analogy=..., stress=..., judge=..., writer=..., garbage=..., crash_on=...)` inspects the JSON schema it is
  asked for to know the stage (`arguments` / `angles` / `judge` / `write`) and answers from the script. `garbage=lambda kind, n: ...` returns invalid JSON on chosen calls;
  `crash_on=("arguments", 2)` raises on the 2nd arguments call; `writer=lambda messages: {...}` fully controls drafts (count `"Rejected"` messages to script a rewrite
  sequence). It counts calls per stage in `.calls` and stores every prompt in `.prompts` — assert on those.
* `FakeTranscriber(transcript)`, `make_transcript([(start_time, "sentence"), ...], duration=...)` (0.4 s per word), `FakeTTS(seconds_per_line=None, fail_on_call=None)` (writes a 700 Hz tone
  whose length follows the text, or a fixed length), `providers(stt, llm, tts)`, `ang(angle, type=..., value=..., novelty=..., confidence=..., after_chunk=...)`.
* **Important:** scripted drafts must pass the *real* quality rules (≥ 8 words, a thought, not narrator-speak, not forced software). That keeps tests honest.

**Writing a pipeline test.** Use `rig(tmp_path, source30, ...)` from `tests/test_pipeline_fakes.py` (30 s source, three fake sentences at 2 s, 12 s and 22 s; give
`ScriptedLLM` its `angles=`/`understanding=` kwargs to control what each stage answers),
then `pipeline.analyze_project(...)` / `generate_project(...)` / `services.render_project(...)`. To check logs, use the `log_lines` fixture (own handler on the `commentary`
logger — `caplog` cannot see these records). To check persisted decisions, load the JSON with the domain models.

**Mutation testing (how the suite was validated).** After adding a behaviour, break it on purpose and confirm a test fails, then restore:
```bash
cp -r src /tmp/src_backup
# edit ONE line (e.g. make quality.generic_hits return [], ignore the spacing rule, skip the editor call)...
pytest -x -q          # must fail
rm -rf src && cp -r /tmp/src_backup src
```
Mutations verified so far include: threshold ignored, quality gate bypassed, timeline uses estimated instead of measured duration, model swap missing from a cache key, models never
released, pause placed exactly at the last word, tiny argument groups no longer merged, angles see only the last sentence, generic-phrase detection removed, the editor never asked,
quality failures accepted, generic angles reaching the writer, the quality floor removed (verifies nothing takes its place), the spacing rule removed (verifies pauses could collide),
the global understanding no longer reaching the angle prompt, and the per-spot reserve fallback removed.

**Evaluating with the REAL model** (the automated tests cannot tell you whether Qwen has the thought): `commentary eval tests/fixtures/<topic>.txt` prints the full report
(grouping, stress test, angles, selection, drafts, verdicts). Run all seven fixtures after any prompt or rule change and read the reports; the questions are "did it examine the
comparison / assumption?", "did it stay on the topic's own terms?", "why was each draft rejected?". Keep notes of results per model; that is the seed of a proper golden set.

**Known test-writing traps.** (1) `caplog` + `propagate=False`. (2) A developed thought costs ~10 s, so in a 30 s test video keep timestamps `min_gap_seconds` (6 s) apart if you want
both to survive selection. (3) `min_first_at_seconds` (3 s) silently rejects early angles. (4) Angles and their `why_interesting` shorter than the word minimums fail validation at
construction (this is intentional — see gotcha 3); use `CommentaryAngle.model_construct` to test the planner's own defensive rejections directly, bypassing the pydantic-level ones.
(5) A scripted draft that overlaps the source too much fails `restates_source`. (6) `ScriptedLLM` auto-derives a plausible `understanding` reply from its `claim`/`analogy` kwargs unless you pass `understanding=` explicitly.

---

## 12. Recipes: how to change things

**Tune a prompt.** Edit `intelligence/prompts.py`, bump that prompt's `*_VERSION`, run `commentary eval` on the fixtures, then `pytest`. Keep examples in prompts about *other* topics. Do not add
wording from a test case (there is a test for this).

**Add an angle type.** (1) Add it to `AngleType` in `domain/analysis.py`; (2) add it to `ANGLE_REACTION` and `EXPECTED_SECONDS` in `planner.py` (a test iterates every type); (3) if it asserts facts
about the world add it to `FACTUAL_TYPES`; (4) describe it in `_ANGLE_TYPES` in `prompts.py`; (5) bump `ANGLES_VERSION`; (6) add a test.

**Add or change a quality rule.** In `quality.check_quality`, append `RuleResult(id=..., detail=..., severity="hard"|"soft")` (hard = never acceptable, soft = warning). Add a case to
`tests/test_quality.py` **and** run the "your own examples" cases (biology/brain/hacking/Elon good reactions must not become hard failures). Prefer soft unless you are sure.
If the rule uses new config, add it to `CommentaryConfig` and it is automatically part of the `select`/`commentary` hashes (`_commentary_cfg_key`).

**Change selection behaviour.** The only two knobs are config: `min_rank_score` (the single floor) and `min_gap_seconds` (spacing). There is deliberately no ceiling or cap to tune — do
not reintroduce one without revisiting this decision explicitly (`test_there_is_no_percentage_ceiling_and_no_per_argument_cap_in_the_config` guards against it). Algorithm changes go in
`planner.select_candidates`; keep the invariant that **every angle gets a `Decision` with a `rule` and a reason**. Update `tests/test_planner.py` and `test_creator_philosophy.py`.

**Add a stage.** Write the stage logic in `intelligence/`, add its artifact path to `Paths`, add a `run_stage(...)` block in `analyze_project` or `generate_project` with an input hash that covers
everything that affects the output (upstream SHA-256s, config values, prompt version, provider fingerprint), call `_record(...)`, and make `debug_report` / `evaluate` aware if useful.

**Add a provider (another LLM backend, another TTS, another STT).** Create `providers/<name>_provider.py` implementing the Protocol (`fingerprint`, the work method, `close()`), import the vendor
library lazily in `_load()` and raise `ProviderError` with an install hint; add the provider name to the `Literal` in the matching config model; return it from `providers/factory.default_providers`;
test it like `tests/test_providers.py` (inject a fake vendor module with `sys.modules`, and check the kwargs against the vendor's real signature).

**Run bigger models or a GPU.** Change only config: `llm.model_path`, `llm.n_gpu_layers`, `llm.n_ctx`, `transcription.model/device/compute_type`. For more context per call raise `analysis.argument_window_chunks`
and `max_tokens_*` carefully (prompt + output must fit `n_ctx`). Nothing else needs to change.

**Add a render profile / output size.** Add it under `profiles:` in the YAML (or to the built-ins in `config.py`). The timeline is unaffected.

**Add a source provider (YouTube etc.).** Implement `SourceProvider` (`can_handle`, `acquire` → `SourceAsset(path, origin)`) in `media/sources.py` and add it to `PROVIDERS` before the local provider's fallback. The rest of the
system only ever sees a local file path.

**Add a timeline event (zoom, caption, overlay).** Add the event model to the discriminated union in `domain/timeline.py` (and its structural rules in `Timeline._check_structure`), teach `render/plan.py` to plan it,
`render/ffmpeg.py` to build its argv (only validated values!), and `render/execute.py` to run it; then have `timeline_builder.py` emit it. Add tests at each layer (`test_timeline`, `test_plan`, `test_ffmpeg_argv`, `test_render_e2e`).

**Expose an API (FastAPI, planned for V2).** Call `app/services.py` and `app/pipeline.py` functions (they take a `Workspace`, a config and optional `Providers`; they return dataclasses). Jobs take minutes, so return a job id and run in the
background; keep **one heavy job per process** (the one-model-in-memory rule) or use a worker per job. All state is already on disk (`project.db` + artifacts), so `status` and `debug` work for polling.

**Add a topic fixture.** Put plain text in `tests/fixtures/<topic>.txt`; `tests/test_creator_philosophy.py` parametrizes over the fixtures directory; run `commentary eval` on it with the real model.

---

## 13. Debugging playbook

| Symptom | Look at | Usual cause / fix |
|---|---|---|
| "0 interruptions" | `commentary debug <project>`, then the `[SUMMARY]` and `[SELECTION]` log lines | Section 4 of the report (angles) empty → the model found nothing or the reply was invalid (`logs/llm_failures/`); angles present but `rejected` → the exact rule is printed; drafts `rejected` → the failed rules and the draft text are printed |
| Angle text is a single word like `hidden_assumption` | `logs/llm_failures/angles_*.json`, `-v` for raw replies | Validator should now trigger a retry; if it persists the model is too weak for the prompt: try `llm.temperature` 0.2-0.4, more `llm.max_retries`, or a larger model |
| `error parsing grammar ... exceeds sane defaults` then an access violation | `structured.inline_schema`, the schema you added | A model schema has string length bounds or a huge array; keep `_KEEP` as is and validate lengths in pydantic instead |
| `OSError: Windows error: 6` at the end of a run | `cli._say` | Should be handled (falls back to the log). If new output uses `click.echo` directly, route it through `_say` |
| A stage re-runs every time | `commentary status`, the stage's hash inputs (section 8) | Something in the hash changes each run (file mtime, a config value); or the stage's outputs are missing |
| A config/prompt change had no effect | Section 8 | The change is not in the stage hash and the item cache still matches. Bump the prompt version, add the setting to the hash, or use `--force` |
| Comment lands mid-word or awkwardly | `analysis/chunks.json` `snap_at`, the transcript word timestamps | `snap_at` is placed inside the silence after the chunk; check Whisper timestamps and `chunk_pause_seconds` |
| `TimelineError ... audio changed after the timeline was written` | `render_project` | A wav was replaced after `generate`; re-run `commentary generate` (the timeline uses measured durations) |
| `output validation failed` | `render/<profile>.render_manifest.json` checks | Dimensions/fps/frame count mismatch: usually a profile or source oddity; check the plan with `commentary render --dry-run` |
| TTS failed on line N | The error names `commentary_NNN`, chunk and time | Fix the cause and re-run `commentary generate`: finished lines are reused |
| Out of memory / very slow | `commentary doctor`, `[LLM] loading ...` line | Close other programs; keep `n_ctx` ≤ 4096; use `transcription.model: base`; lower `analysis.argument_window_chunks`; use `commentary.dev.yaml` |
| Prompt too long for the context window | The `ProviderError` text | Lower `argument_window_chunks` / `chunk_max_words`, or raise `llm.n_ctx` |
| Fewer comments than the defaults would give | `commentary doctor` ("config overrides") | Your `commentary.yaml` pins stricter numbers than the defaults (typical when it was copied from an old `config.example.yaml`). Delete those lines |
| Tests pass but real output is bad | `commentary eval` on the fixtures | The fakes cannot judge model quality; iterate on prompts against the real model |
| Vertical video came out letterboxed | The profile in the render log line | Use `--profile shorts_9_16` |

Useful switches: `commentary -v ...` (DEBUG, raw model replies, every tool command), `analyze --chunks-only` (call-count estimate), `render --dry-run` (plan only), `status`, `debug --full`.

---

## 14. Gotchas and lessons learned

1. **llama-cpp-python (`verbose=False`) swaps stdout/stderr file descriptors while loading a model.** On Windows, click has cached the console handle at import, so later `click.echo` fails with
   `Windows error: 6`. All user-facing output goes through `cli._say`, which falls back to the logger. (Cause read from the library source; the fix is tested by simulating the failure.)
2. **String `maxLength` in a JSON schema explodes llama.cpp grammars.** llama-cpp-python converts `maxLength: 1200` into ~1,200 nested rules; llama.cpp rejects the grammar ("exceeds sane defaults") and then
   crashes on a null pointer. `inline_schema` keeps only safe keywords and lengths are validated after generation. Measured: the commentary grammar went from 13,353 to 522 characters.
3. **Field order is the model's order of thought.** Grammar-constrained decoding writes fields in schema order. Put the reasoning first (`stress_test` before `angles`, `type` before `angle`).
4. **Validators are control flow.** A pydantic validator that raises inside `model_validate` makes `generate_structured` show the message to the model and retry. Use this to teach the model, not just to reject.
5. **Examples in prompts are answers.** A 7B model copies them. Use other topics and assert in a test that no evaluation case leaks in.
6. **Proxies over-prune.** A rule such as "must share two words with the source" rejected general, insightful reactions to a topic. Measure every new rule against the good examples in `tests/test_quality.py` and make
   proxies soft.
7. **Pocket TTS cannot render silence or pauses.** Pacing is the timeline's job (lead-in / tail). It outputs 24 kHz float audio; the renderer resamples.
8. **Measure, don't estimate.** Pause length uses the measured audio duration (ffprobe), the same way the renderer does — `CommentaryStats` reports it, but nothing is rejected for exceeding a total, because there is no total to exceed. Commentary duration is rounded *up* so it never exceeds its pause.
9. **Frame exactness.** Pauses freeze the last frame the viewer saw (`k-1`); all cuts are integer output frames; times are `Fraction`s. Do not introduce floats into `render/plan.py`.
10. **The first argument of every subprocess is a list.** Never build a shell string; never pass model text as an argument. `run_tool` enforces types.
11. **Windows specifics:** no symlinks (sources are used in place), paths may contain backslashes (`safe_relative_path` handles both), `.partial` + `os.replace` for atomic writes.
12. **`faster-whisper.transcribe()` is lazy:** the work happens while iterating the returned generator. Iterate inside the `try`.
13. **A split GGUF** (`...-00001-of-00002.gguf`) loads by pointing at the first shard; the fingerprint only covers that shard.
14. **`logging` propagation is off** for the `commentary` logger (so `caplog` does not see it); tests attach their own handler.
15. **Sanitizer lesson:** an early regex deleted real words (`**Wait**`) while stripping "stage directions". Markdown emphasis is now unwrapped and only a known list of stage directions is removed.
16. **The default render profile is 16:9.** Vertical sources need `--profile shorts_9_16`.
17. **`commentary create` never overwrites:** an existing project name gets `-2`, `-3`, ... 
18. **Config that affects output must be in a stage hash** (or the cache key of the item it affects). `_commentary_cfg_key` covers all of `commentary` except the persona, which is hashed separately.
19. **`config.example.yaml` is copied by users, so every value it pins overrides the code default.** `tests/test_config.py::test_the_example_config_states_the_real_defaults` fails if the example drifts; `commentary doctor` lists a user's overrides.

---

## 15. Status, limits and roadmap

### 15.1 What has been verified

* **Automated:** 272 test cases pass (`pytest`, ~35 s), including whole-pipeline runs with fake models and real ffmpeg renders, resume/crash tests, malformed-model-output tests, and mutation checks (section 11).
* **On the owner's Windows machine (from run logs):** ingest, audio extraction, faster-whisper `small` (int8, CPU) transcription, chunking, loading Qwen 2.5 7B Instruct Q4_K_M (split GGUF) with llama-cpp-python,
  real argument grouping (the Elon clip became one argument with the right claim and comparison), real stress tests, and rendering (a re-encode with zero interruptions).
* **Library APIs** were checked against the installed/downloaded packages: faster-whisper 1.2.1, llama-cpp-python 0.3.35, pocket-tts 3.1.0.

### 15.2 What has NOT been verified (as of writing)

* Quality of the real model's angles and drafts with the current prompts (`commentary eval` on the fixtures is the way to check; the fakes cannot).
* Real Pocket TTS audio end to end, real sound-effect files, and a real render *with* pauses on real footage.
* GPU offload, other operating systems, rotated phone video, HDR/10-bit, multiple audio tracks.
* Very long videos: the audio filter graph grows with the number of pauses and may need chunking.
* Whether a video with a genuinely large number of well-spaced above-floor thoughts (now uncapped) renders and reads well; this needs a real long video, since the fakes cannot judge how many
  thoughts a real model would actually produce.

### 15.3 Not implemented (deliberately deferred)

Captions/overlays; zoom/crop effects; URL sources (YouTube/TikTok/Instagram); intelligent 9:16 reframing (today: focal-point crop); idea-level chunking (today: sentence + pause boundaries);
fact-checking / outside-knowledge lookups (the model can be confidently wrong — read before publishing); multiple creator profiles beyond the free-text `persona`; the HTTP API (planned V2).
**Global understanding is single-pass, not hierarchical:** a 7B context window cannot hold an arbitrarily long transcript in one call, so `understanding.py` only sees the first
`max_understanding_words` (900) words of a longer video and honestly flags `truncated=True`. A summarise-then-summarise hierarchical pass for very long videos (matching the multi-pass
architecture the spec describes) is not built. **Explicit argument-progression tracking and cross-argument "callback" thoughts** (a thought that explicitly says "this contradicts what he said
a minute ago") are not modeled as their own mechanism yet — the global understanding gives the angle stage the *material* to do this (major_arguments, argument_progression), but there is no
dedicated field or stage that traces one argument's state (setup/claim/evidence/counterpoint/conclusion) across the video or links two arguments together explicitly.

### 15.4 Open decisions worth revisiting

* **The single floor (`min_rank_score`, default 3.0):** this is now the only lever between "a video with a lot to say gets a lot of comments" and silence. Raise it for a more selective
  channel; there is intentionally no separate long-form/short-form distinction any more.
* **Editor strictness:** `min_quality_score` 4 / `judge_reject_below` 2 / `accept_with_warnings` true is a creator-friendly default; `accept_with_warnings: false` gives a selective channel.
* **Comment length vs count:** thoughts are sized ~10 s so several fit in a short; longer developed thoughts are possible via `EXPECTED_SECONDS`.
* **A golden evaluation set** with saved real-model outputs per model version.

### 15.5 Design history (why it looks like this)

1. **v1 — gatekeeper:** per-chunk "should we interrupt? default NO" with a yes/no flag and a high score threshold. Result: zero interruptions on videos that clearly deserved commentary.
2. **v2 — brainstorm then rank:** per-chunk ideas, ranked in code, short-form minimum. Fixed the zero, but produced sentence-by-sentence, generic "narrator" output.
3. **v3 — argument-level thinking:** group chunks into arguments, stress-test, angles, rewrite-until-it-is-a-thought quality check. Fixed narration; the quality proxies over-pruned.
4. **v4 — co-host for any topic:** any-topic persona (engineering as habits of mind), 2-4 angles per argument, several comments per argument, hard vs soft rules, reserve angles, `accept_with_warnings`,
   forced-software rule, and full rejection logging (claim, score, exact rule, reason; draft text, failed rule, confidence).
5. **v5 — commentator brain (current):** the biggest inversion so far: understanding comes before reaction. A global understanding pass (`understanding.py`) watches the whole video ONCE, before any
   thought is generated, and is threaded into every argument's angle-generation call, so a thought can be informed by the video's overall topic/thesis/arguments rather than discovering it one
   window at a time. **The percentage-of-source commentary ceiling and the per-argument cap were removed entirely** (not raised, not replaced — removed): commentary length and count are now
   outputs of how much the commentator genuinely has to say. The only two structural limits left are a single, deliberately low quality floor (`min_rank_score`) and spacing (`min_gap_seconds`);
   "zero interruptions" is meant to be a high bar. The reserve-fallback mechanic was narrowed from "keep trying until some minimum count is hit" to "if a selected thought's draft fails, try the
   alternative that was already waiting for that exact spot" — a targeted retry, not a scarcity workaround.

---

## 16. Glossary

* **Argument / cluster** — consecutive chunks that make one point (`ArgumentCluster`, id `arg_NNNN`).
* **Angle** — one specific thing the commentator could say about an argument (`CommentaryAngle`), with a type, why it is interesting, value, novelty, confidence.
* **Stress test** — the model's reasoning about an argument (premise, assumption, alternative, comparison, missing, consequence, expert question), written before any angle.
* **Chunk** — a ~25-word unit of speech with exact timestamps (`chunk_NNNN`).
* **`snap_at`** — the source time just after a chunk's last word, inside the following silence: where an interruption belongs.
* **Interruption point** — the chunk (and its `snap_at`) an angle is attached to (`after_chunk`, else the argument's last chunk).
* **Rank score** — 0-10 number computed in code from an angle's value, novelty and confidence.
* **Decision** — the recorded fate of an angle: selected / reserve / rejected, with the exact `rule` and a reason.
* **Reserve** — valid angles not selected, kept as fallbacks if a selected line cannot be written.
* **Hard / soft rule** — hard rules reject a draft; soft rules only warn.
* **Verdict** — `pass`, `warn` (soft only) or `reject` (hard).
* **Editor / judge** — a second model call that answers the ten quality questions about a draft.
* **Timeline** — the renderer-independent edit: `PAUSE_SOURCE`, `COMMENTARY`, `SOUND_EFFECT` events in *source* time.
* **Pause / freeze** — the source holds its last-seen frame while the commentary plays.
* **Profile** — an output format (size, fps, fit) in config; never in the timeline.
* **Stage / checkpoint** — a resumable unit of work recorded in SQLite with an input hash.
* **Item cache** — per-LLM-answer cache under `analysis/llm_cache/`.
* **Fingerprint** — a string that identifies a file or a provider's settings for cache keys.
* **Provider** — an adapter around a vendor library (Whisper, llama.cpp, Pocket TTS) behind a Protocol.
* **GGUF** — the model file format llama.cpp loads. **GBNF** — llama.cpp's grammar format, used to force valid JSON.
* **Wheel** — a pre-built installable Python package (avoids compiling C++).
