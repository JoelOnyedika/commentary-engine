"""SQLite project state: stages, artifacts, errors. Media files stay on disk."""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS project (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    name TEXT NOT NULL, source_ref TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS stages (
    name TEXT PRIMARY KEY, status TEXT NOT NULL, input_hash TEXT,
    started_at TEXT, finished_at TEXT, error TEXT);
CREATE TABLE IF NOT EXISTS artifacts (
    stage TEXT NOT NULL, kind TEXT NOT NULL, path TEXT NOT NULL,
    size_bytes INTEGER, created_at TEXT NOT NULL,
    PRIMARY KEY (stage, kind, path));
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class StageRecord:
    name: str
    status: str  # running | done | failed
    input_hash: str | None
    started_at: str | None
    finished_at: str | None
    error: str | None


@dataclass(frozen=True)
class ArtifactRecord:
    stage: str
    kind: str
    path: str
    size_bytes: int | None
    created_at: str


class ProjectDB:
    def __init__(self, path: Path) -> None:
        self._conn = sqlite3.connect(path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "ProjectDB":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- project ---------------------------------------------------------------
    def set_project(self, name: str, source_ref: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO project(id, name, source_ref, created_at) VALUES (1, ?, ?, ?)",
            (name, source_ref, _now()),
        )
        self._conn.commit()

    def get_project(self) -> dict[str, str] | None:
        row = self._conn.execute("SELECT name, source_ref, created_at FROM project WHERE id = 1").fetchone()
        return dict(row) if row else None

    # -- stages ----------------------------------------------------------------
    def get_stage(self, name: str) -> StageRecord | None:
        row = self._conn.execute("SELECT * FROM stages WHERE name = ?", (name,)).fetchone()
        return StageRecord(**dict(row)) if row else None

    def list_stages(self) -> list[StageRecord]:
        return [StageRecord(**dict(r)) for r in self._conn.execute("SELECT * FROM stages ORDER BY started_at, name")]

    def begin_stage(self, name: str, input_hash: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO stages(name, status, input_hash, started_at, finished_at, error) "
            "VALUES (?, 'running', ?, ?, NULL, NULL)",
            (name, input_hash, _now()),
        )
        self._conn.commit()

    def finish_stage(self, name: str) -> None:
        self._conn.execute("UPDATE stages SET status='done', finished_at=?, error=NULL WHERE name=?", (_now(), name))
        self._conn.commit()

    def fail_stage(self, name: str, error: str) -> None:
        self._conn.execute("UPDATE stages SET status='failed', finished_at=?, error=? WHERE name=?", (_now(), error[:4000], name))
        self._conn.commit()

    # -- artifacts -------------------------------------------------------------
    def record_artifact(self, stage: str, kind: str, path: str, size_bytes: int | None) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO artifacts(stage, kind, path, size_bytes, created_at) VALUES (?, ?, ?, ?, ?)",
            (stage, kind, path, size_bytes, _now()),
        )
        self._conn.commit()

    def list_artifacts(self) -> list[ArtifactRecord]:
        return [ArtifactRecord(**dict(r)) for r in self._conn.execute("SELECT * FROM artifacts ORDER BY created_at, path")]
