"""Stage-tagged logging: ``[INGEST] ...``, ``[RENDER] ...``."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

_ROOT = "commentary"


class _StageFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        record.stage = record.name.removeprefix(f"{_ROOT}.")
        return super().format(record)


def get_logger(stage: str) -> logging.Logger:
    return logging.getLogger(f"{_ROOT}.{stage}")


def setup_logging(*, verbose: bool = False, log_file: Path | None = None) -> None:
    root = logging.getLogger(_ROOT)
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()
    root.setLevel(logging.DEBUG)
    root.propagate = False

    console = logging.StreamHandler(sys.stderr)
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    console.setFormatter(_StageFormatter("[%(stage)s] %(message)s"))
    root.addHandler(console)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(_StageFormatter("%(asctime)s %(levelname)s [%(stage)s] %(message)s"))
        root.addHandler(fh)


def add_file_log(log_file: Path) -> None:
    """Also write this run to the project's own log file (replaces any previous project log)."""
    root = logging.getLogger(_ROOT)
    for handler in list(root.handlers):
        if isinstance(handler, logging.FileHandler):
            root.removeHandler(handler)
            handler.close()
    log_file.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(_StageFormatter("%(asctime)s %(levelname)s [%(stage)s] %(message)s"))
    root.addHandler(fh)
