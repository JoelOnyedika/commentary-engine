"""Speech-to-text with faster-whisper (API checked against faster-whisper 1.2.1)."""
from __future__ import annotations

import gc
from pathlib import Path

from commentary.config import TranscriptionConfig
from commentary.domain.transcript import Segment, Transcript, Word
from commentary.errors import ProviderError
from commentary.logging_setup import get_logger

_log = get_logger("TRANSCRIBE")


class FasterWhisperProvider:
    def __init__(self, cfg: TranscriptionConfig) -> None:
        self._cfg = cfg
        self._model = None

    @property
    def fingerprint(self) -> str:
        c = self._cfg
        return f"faster-whisper:{c.model}:{c.compute_type}:{c.language}:vad={c.vad_filter}:beam={c.beam_size}"

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ProviderError("faster-whisper is not installed. Run: pip install faster-whisper") from exc
        c = self._cfg
        _log.info("loading Whisper model %r (%s, %s)", c.model, c.device, c.compute_type)
        try:
            self._model = WhisperModel(c.model, device=c.device, compute_type=c.compute_type, cpu_threads=c.cpu_threads)
        except Exception as exc:  # download problems, bad path, unsupported compute type...
            raise ProviderError(
                f"could not load Whisper model {c.model!r}: {exc}. Named models are downloaded from "
                "Hugging Face on first use (needs internet); or set transcription.model to a local model folder."
            ) from exc
        return self._model

    def transcribe(self, audio_path: Path) -> Transcript:
        model = self._load()
        c = self._cfg
        try:
            segments, info = model.transcribe(
                str(audio_path), language=c.language, beam_size=c.beam_size, word_timestamps=True,
                vad_filter=c.vad_filter, condition_on_previous_text=False,
            )
            out: list[Segment] = []
            next_report = 60.0
            for i, seg in enumerate(segments):   # a generator: the real work happens here
                words = [Word(word=w.word, start=max(0.0, w.start), end=max(0.0, w.end), probability=w.probability)
                         for w in (seg.words or [])]
                out.append(Segment(id=i, text=seg.text.strip(), start=max(0.0, seg.start), end=max(0.0, seg.end), words=words))
                if seg.end >= next_report:
                    _log.info("transcribed up to %.0fs of %.0fs", seg.end, info.duration)
                    next_report += 60.0
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(f"transcription failed for {audio_path}: {exc}") from exc
        return Transcript(language=info.language, duration=info.duration, segments=out)

    def close(self) -> None:
        self._model = None
        gc.collect()
