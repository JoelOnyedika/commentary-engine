"""Source acquisition boundary.

The intelligence layer never knows where a video came from. Adding YouTube etc.
later means adding a provider here, nothing else.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from commentary.errors import ProjectError

_URL = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


@dataclass(frozen=True)
class SourceAsset:
    path: Path      # where the original file lives (never modified)
    origin: str     # what the user typed


class SourceProvider(Protocol):
    def can_handle(self, source: str) -> bool: ...
    def acquire(self, source: str) -> SourceAsset: ...


class LocalFileProvider:
    """Uses a local file *in place*: no copy, no symlink (symlinks need admin rights on Windows)."""

    def can_handle(self, source: str) -> bool:
        return not _URL.match(source)

    def acquire(self, source: str) -> SourceAsset:
        path = Path(source).expanduser().resolve()
        if not path.exists():
            raise ProjectError(f"source file does not exist: {path}")
        if not path.is_file():
            raise ProjectError(f"source is not a file: {path}")
        try:
            with path.open("rb") as fh:
                fh.read(1)
        except OSError as exc:
            raise ProjectError(f"source file is not readable: {path} ({exc})") from exc
        return SourceAsset(path=path, origin=source)


PROVIDERS: tuple[SourceProvider, ...] = (LocalFileProvider(),)


def acquire_source(source: str) -> SourceAsset:
    for provider in PROVIDERS:
        if provider.can_handle(source):
            return provider.acquire(source)
    raise ProjectError(
        f"cannot use source {source!r}: URL sources (YouTube, TikTok, Instagram) are not implemented yet. "
        "Download the video yourself and pass the file path."
    )
