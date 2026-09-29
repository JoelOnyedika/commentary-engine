"""Validated application configuration (YAML in, typed models out)."""
from __future__ import annotations

import os
from fractions import Fraction
from pathlib import Path
from typing import Literal, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, field_validator, model_validator

from commentary.domain.analysis import ReactionType
from commentary.domain.timeline import SoundIntent
from commentary.errors import ConfigError
from commentary.logging_setup import get_logger


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RenderProfile(_Model):
    """An output format. Resolution/aspect ratio live here, never in the timeline."""

    width: int = Field(ge=16, le=7680)
    height: int = Field(ge=16, le=7680)
    fps: Union[int, float, str] = "30"
    # contain: whole source visible, bars added.  cover: fill frame, crop the overflow.
    fit: Literal["contain", "cover"] = "contain"
    focal_x: float = Field(default=0.5, ge=0, le=1)  # where cover keeps the frame (0=left,1=right)
    focal_y: float = Field(default=0.5, ge=0, le=1)

    @field_validator("width", "height")
    @classmethod
    def _even(cls, v: int) -> int:
        if v % 2:
            raise ValueError("must be even (H.264 4:2:0 needs even dimensions)")
        return v

    @field_validator("fps", mode="before")
    @classmethod
    def _fps(cls, v: object) -> str:
        text = str(v)
        try:
            fr = Fraction(text)
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError(f"invalid fps {v!r}") from exc
        if not (1 <= fr <= 120):
            raise ValueError("fps must be between 1 and 120")
        return text

    @property
    def frame_rate(self) -> Fraction:
        return Fraction(str(self.fps))


BUILTIN_PROFILES: dict[str, RenderProfile] = {
    "youtube_16_9": RenderProfile(width=1920, height=1080, fit="contain"),
    "shorts_9_16": RenderProfile(width=1080, height=1920, fit="cover"),
    "square_1_1": RenderProfile(width=1080, height=1080, fit="cover"),
}


class ProjectConfig(_Model):
    output_directory: str = "./projects"


class ToolsConfig(_Model):
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"


class RenderConfig(_Model):
    profile: str = "youtube_16_9"
    preset: str = "veryfast"  # x264 speed/size tradeoff; veryfast suits CPU-only boxes
    crf: int = Field(default=20, ge=0, le=51)
    audio_bitrate: str = "192k"
    audio_sample_rate: int = Field(default=48000, ge=8000, le=192000)
    audio_channels: Literal[1, 2] = 2
    ffmpeg_threads: int = Field(default=0, ge=0, le=64)  # 0 = let FFmpeg decide


class SoundEffectsConfig(_Model):
    enabled: bool = True
    volume: float = Field(default=0.6, ge=0, le=2)
    # intent -> audio file (relative paths resolve against the config file's directory)
    assets: dict[SoundIntent, str] = {}


class TranscriptionConfig(_Model):
    provider: Literal["faster_whisper"] = "faster_whisper"
    model: str = "small"            # size name (downloaded on first use) or a local model folder
    device: Literal["cpu", "cuda", "auto"] = "cpu"
    compute_type: str = "int8"      # int8 keeps memory low on CPU
    language: str | None = None     # None = detect
    cpu_threads: int = Field(default=0, ge=0)   # 0 = library default
    beam_size: int = Field(default=1, ge=1, le=10)
    vad_filter: bool = True


class LLMConfig(_Model):
    provider: Literal["llama_cpp"] = "llama_cpp"
    model_path: str | None = None   # relative (to the config file) or absolute; never hardcoded
    n_ctx: int = Field(default=4096, ge=512)
    n_threads: int = Field(default=0, ge=0)     # 0 = half the logical CPUs
    n_batch: int = Field(default=256, ge=32, le=2048)
    n_gpu_layers: int = Field(default=0, ge=0)  # CPU-only by default
    temperature: float = Field(default=0.3, ge=0, le=2)
    seed: int = 7
    max_retries: int = Field(default=2, ge=0, le=3)   # re-asks after malformed/invalid output (the error is shown to the model)


class TTSConfig(_Model):
    provider: Literal["pocket_tts"] = "pocket_tts"
    voice: str = "alba"             # built-in voice name, a local .wav / .safetensors path, or hf:// URL
    language: str | None = None     # None = the library's default (English)


class AnalysisConfig(_Model):
    max_chunks: int | None = Field(default=None, ge=1)   # None = whole video; set ~8 for fast dev runs
    # Smaller chunks = more places a comment can land (a 40 s short needs several, not two).
    chunk_min_words: int = Field(default=8, ge=1)
    chunk_target_words: int = Field(default=25, ge=2)
    chunk_max_words: int = Field(default=60, ge=4)
    chunk_pause_seconds: float = Field(default=0.6, gt=0)
    context_chunks: int = Field(default=1, ge=0, le=4)       # chunks of earlier speech shown as context
    # Arguments: consecutive chunks that belong to one line of thought are grouped, and commentary is planned per argument.
    argument_window_chunks: int = Field(default=10, ge=2, le=30)   # chunks the model groups per call
    argument_min_words: int = Field(default=40, ge=1)              # smaller groups are merged into a neighbour
    max_tokens_arguments: int = Field(default=800, ge=64)
    max_tokens_angles: int = Field(default=1200, ge=64)
    # Global understanding: one pass over the transcript before any thought is generated (see DEVELOPER_GUIDE section 6).
    max_understanding_words: int = Field(default=900, ge=50)   # transcript words fed to that one call; longer videos are honestly flagged as truncated
    max_tokens_understanding: int = Field(default=900, ge=64)

    @model_validator(mode="before")
    @classmethod
    def _renamed_keys(cls, data):
        old = {"understand_window", "opportunity_window", "max_tokens_understand", "max_tokens_opportunity"}
        if isinstance(data, dict) and old & set(data):
            data = {k: v for k, v in data.items() if k not in old}
            get_logger("CONFIG").warning("analysis.understand_window / opportunity_window / max_tokens_* no longer exist "
                                         "(commentary is now planned per argument, not per sentence); ignoring them. Delete them from your config.")
        return data


def _default_reaction_sounds() -> dict[ReactionType, SoundIntent]:
    return {
        ReactionType.REACT: SoundIntent.IMPACT,
        ReactionType.CHALLENGE: SoundIntent.IMPACT,
        ReactionType.CORRECT: SoundIntent.IMPACT,
        ReactionType.REVEAL: SoundIntent.EMPHASIS,
        ReactionType.EMPHASIZE: SoundIntent.EMPHASIS,
        ReactionType.JOKE: SoundIntent.COMEDIC,
        ReactionType.QUESTION: SoundIntent.POP,
    }


class CommentaryConfig(_Model):
    # No commentary-duration ceiling and no cap on comments per argument. Commentary length is an OUTPUT of reasoning
    # (how much the commentator genuinely has to say), never a percentage-of-source INPUT constraint. The unit of
    # selection is "one thought worth expressing", not "one chunk" or "one comment per argument". The only structural
    # limits are spacing (two pauses cannot collide) and a single quality floor (see DEVELOPER_GUIDE section 6).
    min_rank_score: float = Field(default=3.0, ge=0, le=10)     # a thought below this is not worth writing; kept low on purpose ("zero is a high bar")
    # Source that must play between two pauses. This is NOT a frequency limit: it only stops two pauses from stacking into one
    # stutter. It was 6s, which made two quick reactions to consecutive sentences impossible (the second was always demoted).
    min_gap_seconds: float = Field(default=3.0, ge=0)
    min_first_at_seconds: float = Field(default=3.0, ge=0)
    words_per_second: float = Field(default=2.6, gt=0)          # speaking-rate estimate (real TTS length is measured)
    lead_in_seconds: float = Field(default=0.35, ge=0)          # freeze -> voice starts (room for the sound effect)
    tail_seconds: float = Field(default=0.30, ge=0)             # voice ends -> source resumes
    max_retries: int = Field(default=2, ge=0, le=3)             # rewrites of a draft that fails the quality check
    quality_check: bool = True                                  # a second model call judges each draft like a strict editor
    min_quality_score: int = Field(default=4, ge=0, le=10)      # a judge score below this is a warning
    judge_reject_below: int = Field(default=2, ge=0, le=10)     # a judge score below this rejects the draft outright
    accept_with_warnings: bool = True                           # a draft with only soft weaknesses is used ('mediocre beats nothing')
    min_new_word_ratio: float = Field(default=0.4, ge=0, le=1)  # share of the comment's content words that are NOT from the source
    persona: str | None = None                                  # None = built-in curious/skeptical commentator
    reaction_sounds: dict[ReactionType, SoundIntent] = Field(default_factory=_default_reaction_sounds)

    @model_validator(mode="before")
    @classmethod
    def _renamed_keys(cls, data):
        if not isinstance(data, dict):
            return data
        removed = {"min_value_threshold", "max_ratio", "shorts_ratio", "long_form_ratio", "shorts_max_seconds",
                   "short_form_floor", "min_interruptions_short_form", "max_comments_per_argument"}
        hit = removed & set(data)
        if hit:
            data = {k: v for k, v in data.items() if k not in removed}
            get_logger("CONFIG").warning(
                "commentary.%s no longer exist: there is no commentary-duration ceiling and no cap on comments per "
                "argument any more (commentary length is an output of reasoning, not a percentage input). "
                "commentary.min_rank_score (default 3.0) is now the only threshold. Delete these lines from your config.",
                ", ".join(sorted(hit)))
        return data


class AppConfig(_Model):
    version: Literal[1] = 1
    project: ProjectConfig = ProjectConfig()
    tools: ToolsConfig = ToolsConfig()
    render: RenderConfig = RenderConfig()
    profiles: dict[str, RenderProfile] = {}
    sound_effects: SoundEffectsConfig = SoundEffectsConfig()
    transcription: TranscriptionConfig = TranscriptionConfig()
    llm: LLMConfig = LLMConfig()
    tts: TTSConfig = TTSConfig()
    analysis: AnalysisConfig = AnalysisConfig()
    commentary: CommentaryConfig = CommentaryConfig()

    _base_dir: Path = PrivateAttr(default_factory=Path.cwd)

    @property
    def base_dir(self) -> Path:
        return self._base_dir

    def resolve_path(self, value: str) -> Path:
        p = Path(value).expanduser()
        return p if p.is_absolute() else (self._base_dir / p).resolve()

    def all_profiles(self) -> dict[str, RenderProfile]:
        return {**BUILTIN_PROFILES, **self.profiles}

    def get_profile(self, name: str | None = None) -> tuple[str, RenderProfile]:
        name = name or self.render.profile
        profiles = self.all_profiles()
        if name not in profiles:
            raise ConfigError(f"unknown render profile {name!r}; available: {', '.join(sorted(profiles))}")
        return name, profiles[name]

    def llm_model_path(self) -> Path:
        if not self.llm.model_path:
            raise ConfigError("llm.model_path is not set. Point it at your .gguf file (relative to the config file, or absolute).")
        return self.resolve_path(self.llm.model_path)

    def sound_effect_paths(self) -> dict[SoundIntent, Path]:
        return {intent: self.resolve_path(p) for intent, p in self.sound_effects.assets.items()}


def load_config(path: Path | None = None) -> AppConfig:
    """Load config from ``path``, else $COMMENTARY_CONFIG, else ./commentary.yaml, else defaults."""
    if path is None:
        env = os.environ.get("COMMENTARY_CONFIG")
        if env:
            path = Path(env)
        elif Path("commentary.yaml").is_file():
            path = Path("commentary.yaml")
    if path is None:
        return AppConfig()

    path = path.expanduser()
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except OSError as exc:
        raise ConfigError(f"cannot read config {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"config {path} is not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"config {path} must contain a mapping at the top level")
    try:
        cfg = AppConfig.model_validate(data)
    except ValidationError as exc:
        lines = [f"  - {'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()]
        raise ConfigError(f"invalid config {path}:\n" + "\n".join(lines)) from exc
    cfg._base_dir = path.resolve().parent
    return cfg
