# Commentary Engine

A local-first CLI that watches a source video and decides — often — **not** to interrupt. When something is worth
saying, the source **freezes**, your commentary plays (voice + optional sound effect), and the source **resumes**.
There is no avatar, character or presenter: the source video is always the visual foundation.

For developers taking over the project, read **[DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md)**: architecture, every file, how they connect, recipes and a debugging playbook.

- **Milestone 1** (done): the deterministic FFmpeg render spine, driven by a timeline file.
- **Milestone 2** (this version): Whisper transcription, a local GGUF LLM that proposes and writes the interruptions,
  and Pocket TTS that voices them. They write the same timeline Milestone 1 renders.

The LLM only ever produces *structured intent* (JSON). Deterministic code enforces the budget, spacing and quality rules
and builds the timeline. No model output ever reaches an FFmpeg command line.

## Install

Needs Python 3.10+ and FFmpeg/FFprobe (with libx264) on PATH. Tested with FFmpeg 6.1 (`amix normalize=0` needs 4.4+).

    pip install -e ".[dev]"
    pytest                     # ~40 s; real renders with FAKE AI models, needs ffmpeg
    pytest -m "not media"      # pure unit tests, no ffmpeg

### The AI packages (Milestone 2)

From the project folder, one command installs everything (the AI libraries and the `commentary` command itself):

    pip install -r requirements.txt

`pocket-tts` brings PyTorch with it (large download). `requirements.txt` uses the prebuilt CPU wheels for
`llama-cpp-python`; delete the `--extra-index-url` line if you would rather compile it with Visual Studio.
Then copy `config.example.yaml` to `commentary.yaml`, set `llm.model_path` to your Qwen 2.5 7B `.gguf` file, and check
the setup **without loading any model**:

    commentary doctor

## Use — the AI pipeline

    commentary create my_video.mp4 --name demo
    commentary analyze demo --chunks-only    # transcribe + chunk, then STOP and print how many LLM calls the analysis needs
    commentary analyze demo                  # + understand each chunk, decide where to interrupt
    commentary generate demo                 # pick the worthwhile ones, write + voice them, build the timeline
    commentary render demo --profile shorts_9_16
    commentary run my_video.mp4              # all of the above in one go

Every stage writes a readable JSON file you can open, and every stage resumes: re-running skips finished work, a crash
in the middle of the LLM stage continues from the last finished window, and changing a rule (say
`commentary.min_value_threshold`) re-plans without asking the model anything it already answered.

| File | What it tells you |
|---|---|
| `transcript/transcript.json` | words with timestamps |
| `analysis/chunks.json` | units of speech, and `snap_at`: where an interruption after each one would land |
| `analysis/understanding.json` | the video's topic, thesis, major arguments, claims, assumptions and more — formed once, before any reaction |
| `analysis/arguments.json` | the arguments (grouped chunks), each with its claim, the comparison drawn, and every repair the code made |
| `analysis/angles.json` | per argument: the stress test, and the angles found (type, why interesting, value, novelty, confidence) |
| `commentary/selection.json` | every idea's decision (selected / reserve / rejected) with its reason |
| `commentary/commentary.json`, `voiced.json` | the words, what each adds, every writing attempt with its quality verdict, then the measured audio |
| `timeline/timeline.json` | the final edit, in Milestone 1's format |
| `logs/llm_failures/` | anything the model answered badly, with the exact prompt and reply |

### How it decides

The commentator is a **co-host who has already watched the whole video once**, not a narrator reacting sentence by sentence.

1. **Chunking** splits at sentence ends and pauses (about 25 words). Chunks are raw pieces; thinking does not happen per chunk.
2. **Global understanding** (one pass, before any reaction is planned): the model watches the whole transcript and forms a mental
   model — overall topic, main thesis, major arguments, claims, assumptions, comparisons, contradictions, uncertainties,
   controversial claims, misconceptions, missing context, implications, examples, the speaker's position, how the argument
   builds, conclusions. Every field is allowed to be empty. This is what lets later reactions "already know where this is going".
3. **Arguments**: the model groups consecutive chunks that make one point. An escalating series of sentences is **one**
   argument, not several. The code repairs the grouping and merges groups under 40 words.
4. **Stress test, then thoughts**: for each argument the model sees the whole argument, what came before and after, *and* the
   global understanding, so it can reference an earlier point or anticipate where things are going. It first tests the claim
   (premise and evidence, assumptions, alternative explanations, whether a comparison holds, what's missing, what follows, what
   a specialist would question), then proposes thoughts: hidden assumptions, alternative readings, counterarguments, tradeoffs,
   counterexamples, real-world examples, thought experiments, agreement with a reason, a joke that fits, and more. An interesting
   claim is reason enough — it does not have to be wrong, controversial, or surprising. It neither agrees nor disagrees by reflex.
5. **Selection** (plain code): **there is no commentary-duration ceiling and no cap on comments per argument.** Commentary length
   is an output of how many thoughts genuinely earn their place, never a percentage of the source. Every thought above a single,
   deliberately low quality floor is used, spaced at least 6 s apart; the only reason one is dropped is that it collides in time
   with a stronger one (it becomes a fallback for that spot, not a rejection). A vague or generic thought is rejected before
   anything is written. Zero comments is meant to be a **high bar**: it only happens when nothing clears the floor, not the
   default outcome of an aggressive filter.
6. **Writing**: the model gets the thought, its own stress-test notes, the argument up to the pause, what comes next, and what
   the video is about overall, and speaks it the way a person would think aloud.
7. **Quality check** (creator-friendly): *hard* rules reject a draft — narrator phrases ("that's a bold claim", "we need more
   evidence"), explaining a reference instead of making a point, restating the source, dragging software into an unrelated topic.
   *Soft* rules only warn (not specific enough, no developed thought): such a draft is used, marked "accepted with warnings"
   (`accept_with_warnings: false` makes it strict). A rejected draft is rewritten with the reasons shown to the model, up to
   twice; if the selected thought still fails, the fallback thought held for that same spot is tried before giving up on it.
8. **Voice**: Pocket TTS. The timeline uses the **measured** length of each audio file.

Every discarded thought and draft is logged with its claim, score, the exact rule, and the reason. Full details:
**[DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md)** (architecture, every file, recipes, debugging).

### Sound effects (optional)

A short sound can play at the moment the video freezes. **You have to supply the files** — none are bundled. The default
config looks for `assets/impact.wav` (next to `commentary.yaml`; there is an `assets/` folder in the project for it).
If the file is missing you only get a warning and interruptions play without a sound; set `sound_effects.enabled: false`
to silence the warning.

Which sound plays depends on the kind of interruption (all of this is in `commentary.reaction_sounds`, and only sounds
you have a file for are used):

| Sound name in `sound_effects.assets` | Used for |
|---|---|
| `impact` | react, challenge, correct |
| `emphasis` | reveal, emphasize |
| `comedic` | joke |
| `pop` | question |

Start with just `impact`. Example:

    sound_effects:
      enabled: true
      volume: 0.6
      assets:
        impact: assets/impact.wav
        comedic: assets/boing.wav

What to look for: a **short** clip, roughly 0.3-1 second (the voice starts about 0.35 s after the freeze). `.wav` is what
was tested; `.mp3` should also work since FFmpeg reads it. Search terms that work well: `impact sound effect`,
`cinematic hit sound effect`, `record scratch sound effect`, `bass drop short sound effect`, `pop sound effect`.
Good free places: **Pixabay** (pixabay.com/sound-effects), **Freesound** (freesound.org — filter the license to CC0),
**Kenney** (kenney.nl, CC0). Check the license on each download page, especially if you will publish or monetize the video.

### Running on 8 GB of RAM

Only **one** model is ever in memory: Whisper is released before the LLM loads, and the LLM before Pocket TTS loads
(tested). Qwen 2.5 7B at Q4 is roughly 4.5-5 GB on its own, so close browsers and other heavy programs while it runs.
Defaults are chosen for that: `n_ctx: 4096`, `n_batch: 256`, CPU only, Whisper `small` in `int8`. If `commentary doctor`
warns, or loading fails, set `transcription.model: base` and keep `n_ctx` at 4096 or lower.
When you upgrade RAM or add a GPU, only `config.yaml` changes (`llm.n_gpu_layers`, a bigger `model_path`, `transcription.device`).

A 7B model on CPU is slow, and this is the part you should measure on your own machine. Run `analyze --chunks-only`
first to see the number of LLM calls, and use `commentary.dev.yaml` (first 8 chunks, smaller Whisper) for the first real run.
The first run downloads the Whisper model and Pocket TTS voice from Hugging Face, so it needs internet once.

## Use — Milestone 1 (hand-written timeline)

    commentary create my_video.mp4 --name demo     # inspect + create projects/demo/
    # put commentary audio in projects/demo/commentary/ (WAV etc.)
    commentary render demo --timeline examples/timeline.example.json --dry-run   # check the plan
    commentary render demo --profile shorts_9_16
    commentary status demo

`render` is resumable: unchanged inputs are skipped, and if you change one pause only the
video segments that differ are re-encoded. `--force` re-renders.
Errors are one clear line, exit code 2. Use `-v` to see every FFmpeg command.

## The timeline

All `at` values are **source time**. Output time is derived (each pause pushes later material back).

    PAUSE_SOURCE   at, duration            freeze on the last frame shown, for `duration` s
    COMMENTARY     at, offset, duration,   play `audio` inside that pause; `duration` is the MEASURED
                   audio, script           length of the file (checked against the real file)
    SOUND_EFFECT   at, offset, intent      play the asset configured for that intent

Example: source 6 s, pause at 2.0 s for 2.0 s, pause at 4.0 s for 1.0 s → output 9.0 s.
Output 0–2 s plays, 2–4 s frozen, 4–6 s plays, 6–7 s frozen, 7–9 s plays. The second pause starts
at *output* 6.0 s, not 4.0 s, and the renderer does that arithmetic so the timeline author never has to.

`PLAY_SOURCE` / `RESUME_SOURCE` are not stored: they follow from the pauses, and storing them would let
the file contradict itself. Commentary must fit inside its pause; sound effects may run past it.

## Layout

    src/commentary/
      domain/    timeline + media schemas (pydantic)        config.py   validated YAML config, output profiles
      media/     ffprobe, source providers, safe subprocess  render/     plan (pure) -> ffmpeg argv (pure) -> execute -> validate
      storage/   project folders + SQLite state             pipeline/   resumable stage runner
      app/       services the CLI calls                     cli.py      thin click front end (no logic)

    projects/<name>/  source/ audio/ transcript/ analysis/ commentary/ timeline/ assets/ captions/
                      render/ logs/ metadata/  project.db
    render/<profile>.mp4, <profile>.render_manifest.json (plan + validation results), work/<profile>/ (cached segments)

## Why it is built this way

- **Frame-exact by construction.** Every cut is an integer output frame; audio boundaries derive from cumulative
  frame positions, so audio and video lengths agree to the sample however many pauses there are. A 60 s / 6-pause /
  29.97 fps test gives exactly the planned 2331 frames and audio/video stream lengths within 0.3 ms.
- **Segments, not one giant filter graph.** Video is cut into small cached segments and joined by stream copy.
  Memory stays flat (144 MB peak on the 720p test) and an interrupted render resumes. Audio is one streaming pass.
- **Nothing untrusted reaches a command line.** argv lists only, no shell; timeline paths must be project-relative
  (no `..`, no absolute/UNC paths); commentary `script` text is data and never appears in any FFmpeg argument (tested).
- **Original source is never touched** and is used in place (no copy, no symlink). A changed source is detected.
- **Local persistence is SQLite per project** (stages, artifacts, errors); media stays on disk.

## Troubleshooting

- **`OSError: Windows error: 6` after everything finished.** The video was rendered fine; only the final printout failed.
  Most likely cause: llama-cpp-python swaps the console's output handles while loading the model, and click keeps using the
  old one. Fixed in this version by falling back to the log for result lines. (Cause read from the library source, not
  reproduced on Windows.)
- **"0 interruptions".** Run `commentary debug <project>`. Section 1 shows whether the transcript is sane (a misheard
  transcript means nothing good can follow), section 2 the chunks, section 4 every idea the model had, section 5 what
  happened to each one and why. If section 4 is empty the model produced no ideas; check `logs/llm_failures/`.
- **Old `commentary.yaml` values.** `commentary.min_value_threshold` was replaced by `min_rank_score` (the old value is
  ignored with a warning). `analysis.understand_window`, `opportunity_window` and `max_tokens_*` no longer exist (ignored with a warning;
  delete them). If you copied the example config earlier, re-copy its `analysis:` and `commentary:` sections.
- **Vertical (phone) source video.** Use `--profile shorts_9_16`; the default profile is 16:9 and will letterbox/crop it.

## Honest status of Milestone 2

**Verified:** 268 automated tests, including whole-pipeline runs with fake models and a real FFmpeg render (pause lands in the
silence after the speech, right frames frozen, sound effect + voice at the right output times, budget enforced on measured
audio, crash-resume, malformed model output, one-model-at-a-time). Seven deliberate code breakages were each caught.
The real-library calls were checked against the actual packages: faster-whisper 1.2.1 (installed), llama-cpp-python 0.3.35
and pocket-tts 3.1.0 (source read).

**Not verified:** the real models have never run here (the sandbox cannot download them). Untested with real models:
Qwen 2.5 7B's answer quality and speed, whether its JSON stays within the prompts' limits, Pocket TTS audio, Windows.
Expect prompt tuning after your first real run; `logs/llm_failures/` and the `analysis/*.json` files show exactly what
to tune. Model-written commentary is not fact-checked: there is no outside-knowledge lookup yet, and a 7B model can be
confidently wrong, so read what it says before publishing.

## Not done yet (on purpose)

Captions, overlays, zoom/crop effects, URL sources (YouTube/TikTok/Instagram), smarter idea-level chunking, fact-checking,
multiple creator profiles, the API. Not yet tested: Windows, rotated phone
videos, HDR/10-bit sources, sources with several audio tracks (the first is used), very long videos with dozens of
pauses (the audio filter graph is passed on the command line and grows with each pause).
`shorts_9_16` uses a plain centre/focal crop; real reframing is a later feature behind the same profile setting.
