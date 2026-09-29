"""Project directory layout on disk."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from commentary.errors import ProjectError
from commentary.paths import slugify

PROJECT_SUBDIRS = (
    "source", "audio", "transcript", "analysis", "commentary",
    "timeline", "assets", "captions", "render", "logs", "metadata",
)
DB_NAME = "project.db"


@dataclass(frozen=True)
class Workspace:
    root: Path

    @property
    def db_path(self) -> Path:
        return self.root / DB_NAME

    @property
    def manifest_path(self) -> Path:
        return self.root / "metadata" / "manifest.json"

    @property
    def timeline_path(self) -> Path:
        return self.root / "timeline" / "timeline.json"

    @property
    def render_dir(self) -> Path:
        return self.root / "render"

    @property
    def log_path(self) -> Path:
        return self.root / "logs" / "commentary.log"

    def relative(self, path: Path) -> str:
        return path.resolve().relative_to(self.root.resolve()).as_posix()

    @classmethod
    def create(cls, parent: Path, name: str) -> "Workspace":
        parent.mkdir(parents=True, exist_ok=True)
        base = slugify(name)
        for n in range(1, 1000):
            candidate = parent / (base if n == 1 else f"{base}-{n}")
            try:
                candidate.mkdir()
            except FileExistsError:
                continue
            for sub in PROJECT_SUBDIRS:
                (candidate / sub).mkdir()
            return cls(candidate.resolve())
        raise ProjectError(f"could not find a free project directory name under {parent}")

    @classmethod
    def open(cls, root: Path) -> "Workspace":
        root = root.expanduser().resolve()
        if not (root / DB_NAME).is_file():
            raise ProjectError(f"{root} is not a project (no {DB_NAME}). Create one with: commentary create <video>")
        return cls(root)
