"""The one place external programs are started.

Rules: argv is always a list (never a shell string), ``shell=False``, every
argument must be a ``str`` without NUL bytes, failures carry the stderr tail.
"""
from __future__ import annotations

import subprocess
from typing import Sequence

from commentary.errors import ToolError
from commentary.logging_setup import get_logger

_log = get_logger("TOOLS")
_TAIL_LINES = 20


def run_tool(argv: Sequence[str], *, timeout: float | None = None) -> subprocess.CompletedProcess[str]:
    args = list(argv)
    if not args:
        raise ValueError("empty argv")
    for a in args:
        if not isinstance(a, str) or "\x00" in a:
            raise ValueError(f"invalid subprocess argument: {a!r}")
    _log.debug("run: %s", " ".join(args))
    try:
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            shell=False,
            check=False,
        )
    except FileNotFoundError as exc:
        raise ToolError(
            f"executable not found: {args[0]!r}. Install it, or set tools.ffmpeg / tools.ffprobe in the config.",
            argv=args,
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise ToolError(f"{args[0]} timed out after {timeout}s", argv=args) from exc
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or "").strip().splitlines()[-_TAIL_LINES:])
        raise ToolError(f"{args[0]} exited with status {proc.returncode}", argv=args, returncode=proc.returncode, stderr_tail=tail)
    return proc
