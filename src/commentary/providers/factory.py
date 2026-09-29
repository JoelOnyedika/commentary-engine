"""Build the default (real) providers from the config. Tests pass their own ``Providers``."""
from __future__ import annotations

from pathlib import Path

from commentary.config import AppConfig
from commentary.providers.base import Providers


def _voice_arg(config: AppConfig) -> str | Path:
    """A built-in name or URL stays a string; anything that looks like a file becomes an absolute Path."""
    v = config.tts.voice
    looks_like_file = v.lower().endswith((".wav", ".safetensors", ".flac", ".mp3")) or "/" in v or "\\" in v
    if "://" in v or not looks_like_file:
        return v
    return config.resolve_path(v)


def default_providers(config: AppConfig) -> Providers:
    def transcriber():
        from commentary.providers.whisper_provider import FasterWhisperProvider
        return FasterWhisperProvider(config.transcription)

    def llm():
        from commentary.providers.llama_provider import LlamaCppProvider
        return LlamaCppProvider(config.llm, config.llm_model_path())

    def tts():
        from commentary.providers.pocket_provider import PocketTTSProvider
        return PocketTTSProvider(config.tts, _voice_arg(config))

    return Providers(transcriber=transcriber, llm=llm, tts=tts)
