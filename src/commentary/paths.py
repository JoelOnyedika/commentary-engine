"""Path helpers for untrusted input (timeline files, project names)."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path, PurePosixPath, PureWindowsPath


def safe_relative_path(value: str) -> str:
    """Validate a project-relative path that came from untrusted data.

    Rejects absolute paths (POSIX or Windows), drive letters, ``..`` segments
    and NUL bytes. Harmless ``.`` and doubled slashes are normalised away.
    Returns the normalised POSIX form.
    """
    if not isinstance(value, str) or not value:
        raise ValueError("path must be a non-empty string")
    if "\x00" in value:
        raise ValueError("path contains a NUL byte")
    win = PureWindowsPath(value)
    if win.drive or win.root or PurePosixPath(value).is_absolute():
        raise ValueError("path must be relative to the project directory")
    parts = PurePosixPath(value.replace("\\", "/")).parts
    if not parts:
        raise ValueError("path must name a file")
    if ".." in parts:
        raise ValueError("path must not contain '..'")
    return PurePosixPath(*parts).as_posix()


def resolve_inside(root: Path, relative: str) -> Path:
    """Resolve ``relative`` under ``root`` and refuse anything that escapes it."""
    rel = safe_relative_path(relative)
    root_resolved = root.resolve()
    candidate = (root_resolved / rel).resolve()
    if not candidate.is_relative_to(root_resolved):
        raise ValueError(f"path {relative!r} escapes the project directory")
    return candidate


def slugify(name: str, *, default: str = "project", max_len: int = 60) -> str:
    """Turn arbitrary text into a safe directory name."""
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^a-zA-Z0-9._-]+", "-", text).strip("-._").lower()
    return text[:max_len].strip("-._") or default
