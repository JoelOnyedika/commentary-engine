"""Errors this application raises on purpose.

Every one of these is meant to be shown to the user as a clear message, not a
traceback. Anything that is *not* a CommentaryError is a bug.
"""
from __future__ import annotations

from typing import Sequence


class CommentaryError(Exception):
    """Base class for all intentional errors."""


class ConfigError(CommentaryError):
    """Configuration file is missing, malformed, or inconsistent."""


class ProjectError(CommentaryError):
    """Project / workspace / source-acquisition problem."""


class MediaError(CommentaryError):
    """A media file is unreadable or does not have what we need."""


class TimelineError(CommentaryError):
    """The timeline is invalid, or inconsistent with the media it refers to."""


class RenderError(CommentaryError):
    """Rendering or output validation failed."""


class ProviderError(CommentaryError):
    """An AI provider (speech-to-text, LLM, TTS) is missing, misconfigured, or failed."""


class ToolError(CommentaryError):
    """An external tool (ffmpeg/ffprobe) failed or could not be started."""

    def __init__(
        self,
        message: str,
        *,
        argv: Sequence[str] | None = None,
        returncode: int | None = None,
        stderr_tail: str = "",
    ) -> None:
        super().__init__(message)
        self.argv = list(argv) if argv else []
        self.returncode = returncode
        self.stderr_tail = stderr_tail

    def __str__(self) -> str:
        text = super().__str__()
        if self.stderr_tail:
            text += "\n--- tool stderr (tail) ---\n" + self.stderr_tail
        return text
