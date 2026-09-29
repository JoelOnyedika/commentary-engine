"""Per-item result cache so a crashed 40-minute LLM stage resumes where it stopped."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def cache_key(*parts: object) -> str:
    blob = json.dumps(parts, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


class ItemCache:
    def __init__(self, directory: Path) -> None:
        self._dir = directory

    def get(self, key: str) -> dict | None:
        path = self._dir / f"{key}.json"
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None   # a torn/corrupt file is simply a miss

    def put(self, key: str, value: dict) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        tmp = self._dir / f"{key}.partial"
        tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self._dir / f"{key}.json")
