"""Pocket TTS by Kyutai (API checked against pocket-tts 3.1.0).

Verified against the installed package source: ``TTSModel.load_model(language=...)`` (classmethod),
``model.get_state_for_audio_prompt(voice)`` (built-in name, Path, URL or .safetensors),
``model.generate_audio(state, text)`` -> tensor [channels, samples], ``model.sample_rate``.
Pocket TTS cannot render silence/pauses from text, so pacing lives in the timeline.
"""
from __future__ import annotations

import gc
import os
from pathlib import Path

from commentary.config import TTSConfig
from commentary.errors import ProviderError
from commentary.logging_setup import get_logger
from commentary.providers.base import TTSResult

_log = get_logger("TTS")


class PocketTTSProvider:
    def __init__(self, cfg: TTSConfig, voice: str | Path) -> None:
        self._cfg = cfg
        self._voice = voice
        self._model = None
        self._state = None

    @property
    def fingerprint(self) -> str:
        return f"pocket-tts:{self._voice}:{self._cfg.language}"

    def _load(self):
        if self._model is not None:
            return self._model, self._state
        try:
            from pocket_tts import TTSModel
        except ImportError as exc:
            raise ProviderError("pocket-tts is not installed. Run: pip install pocket-tts (it needs PyTorch >= 2.5)") from exc
        _log.info("loading Pocket TTS (voice %s)", self._voice)
        try:
            model = TTSModel.load_model(language=self._cfg.language)
            state = model.get_state_for_audio_prompt(self._voice)   # slow: done once, then reused for every line
        except Exception as exc:
            raise ProviderError(
                f"could not load Pocket TTS / voice {self._voice!r}: {exc}. Model and built-in voices are downloaded "
                "from Hugging Face on first use (needs internet)."
            ) from exc
        self._model, self._state = model, state
        return model, state

    def synthesize(self, text: str, out_path: Path) -> TTSResult:
        import numpy as np
        from scipy.io import wavfile   # a dependency of pocket-tts itself

        model, state = self._load()
        try:
            audio = model.generate_audio(state, text)
            samples = np.asarray(audio.detach().cpu().numpy(), dtype="float32")
        except Exception as exc:
            raise ProviderError(f"Pocket TTS failed on {text[:60]!r}: {exc}") from exc
        if samples.ndim == 2:
            samples = samples[0] if samples.shape[0] == 1 else samples.T
        sr = int(model.sample_rate)
        if samples.size == 0:
            raise ProviderError(f"Pocket TTS produced no audio for {text[:60]!r}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_name(out_path.stem + ".partial.wav")
        wavfile.write(str(tmp), sr, samples)
        os.replace(tmp, out_path)
        return TTSResult(path=out_path, duration=samples.shape[0] / sr, sample_rate=sr)

    def close(self) -> None:
        self._model = None
        self._state = None
        gc.collect()
