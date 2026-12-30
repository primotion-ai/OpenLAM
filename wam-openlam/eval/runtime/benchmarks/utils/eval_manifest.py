"""Read episode manifests and validate task entries before simulator launch."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping


def _validate_json(value: Any, path: str = "$") -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite number at {path}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"non-string object key at {path}: {key!r}")
            _validate_json(item, f"{path}.{key}")
        return
    raise TypeError(f"non-JSON value at {path}: {type(value).__name__}")


def seal_manifest(body: Mapping[str, Any]) -> dict[str, Any]:
    value = dict(body)
    _validate_json(value)
    entries = value.get("entries")
    if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
        raise ValueError("episode-manifest entries must be a list of objects")
    return value


def load_manifest(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("episode manifest must be a JSON object")
    return seal_manifest(value)


def select_entries(manifest: Mapping[str, Any], start: int, count: int) -> list[dict[str, Any]]:
    if isinstance(start, bool) or not isinstance(start, int) or start < 0:
        raise ValueError("episode_start must be a non-negative integer")
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("num_episodes must be a positive integer")
    entries = manifest["entries"]
    if start + count > len(entries):
        raise ValueError(f"episode range {start}:{start + count} exceeds sealed manifest size {len(entries)}")
    return [dict(entry) for entry in entries[start : start + count]]
