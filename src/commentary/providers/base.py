"""Provider boundaries: the rest of the app depends on these, never on a vendor library.

Lifecycle (important on an 8 GB machine): a provider loads its model lazily on first use and
frees it in ``close()``. The pipeline only ever keeps ONE model in memory at a time.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Protocol, TypeVar

from commentary.domain.transcript import Transcript


@dataclass(frozen=True)
class TTSResult:
    path: Path
    duration: float      # measured from the audio actually written
    sample_rate: int


class TranscriptionProvider(Protocol):
    @property
    def fingerprint(self) -> str: ...
    def transcribe(self, audio_path: Path) -> Transcript: ...
    def close(self) -> None: ...


class LLMProvider(Protocol):
    @property
    def fingerprint(self) -> str: ...
    def generate(self, messages: list[dict], *, schema: dict, max_tokens: int, temperature: float) -> str:
        """Return the raw text of one JSON reply constrained by ``schema`` where the backend supports it."""
        ...
    def close(self) -> None: ...


class TTSProvider(Protocol):
    @property
    def fingerprint(self) -> str: ...
    def synthesize(self, text: str, out_path: Path) -> TTSResult: ...
    def close(self) -> None: ...


P = TypeVar("P", TranscriptionProvider, LLMProvider, TTSProvider)


@contextmanager
def loaded(factory: Callable[[], P]) -> Iterator[P]:
    """Create a provider, hand it out, and always release its model afterwards."""
    provider = factory()
    try:
        yield provider
    finally:
        provider.close()


@dataclass(frozen=True)
class Providers:
    """Factories (not instances) so nothing is created, or loaded, unless a stage actually needs it."""
    transcriber: Callable[[], TranscriptionProvider]
    llm: Callable[[], LLMProvider]
    tts: Callable[[], TTSProvider]
