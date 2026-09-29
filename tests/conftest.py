from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from commentary.config import AppConfig

HAVE_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def pytest_collection_modifyitems(config, items):
    if HAVE_FFMPEG:
        return
    skip = pytest.mark.skip(reason="ffmpeg/ffprobe not on PATH")
    for item in items:
        if "media" in item.keywords:
            item.add_marker(skip)


def make_config(tmp_path: Path, *, sfx: Path | None = None, extra: dict | None = None) -> AppConfig:
    data: dict = {
        "project": {"output_directory": str(tmp_path / "projects")},
        # small profiles keep real renders fast
        "profiles": {
            "t169": {"width": 640, "height": 360, "fit": "contain"},
            "t916": {"width": 360, "height": 640, "fit": "cover"},
            "t2997": {"width": 640, "height": 360, "fps": "30000/1001"},
        },
        "render": {"profile": "t169"},
    }
    if sfx is not None:
        data["sound_effects"] = {"assets": {"impact": str(sfx)}}
    if extra:
        data.update(extra)
    return AppConfig.model_validate(data)


@pytest.fixture
def config(tmp_path: Path) -> AppConfig:
    return make_config(tmp_path)


import logging  # noqa: E402


@pytest.fixture
def log_lines():
    lines: list[str] = []

    class Grab(logging.Handler):
        def emit(self, record):
            lines.append(f"[{record.name.removeprefix('commentary.')}] {record.getMessage()}")

    handler, logger = Grab(), logging.getLogger("commentary")
    old = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    yield lines
    logger.removeHandler(handler)
    logger.setLevel(old)
