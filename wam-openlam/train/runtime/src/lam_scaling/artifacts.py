"""Small content-addressed artifacts shared by extraction, evaluation and reports."""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


def file_sha256(path: Path) -> str:
    """Hash a file in bounded memory."""
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path: Path) -> dict:
    """Read an object, rejecting non-standard NaN/Infinity values."""

    def invalid(value):
        raise ValueError(f"Nonfinite JSON value: {value}")

    result = json.loads(path.read_text(encoding="utf8"), parse_constant=invalid)
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return result


def write_json(path: Path, value: dict) -> None:
    """Replace one JSON artifact atomically; callers own overwrite policy and locking."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w", encoding="utf8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def contained_path(root: Path, relative: str) -> Path:
    """Reject absolute paths, traversal and symlinks that leave an artifact directory."""
    if Path(relative).is_absolute():
        raise ValueError("Artifact references must be relative")
    result = (root / relative).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError("Artifact reference escapes its directory")
    return result


@contextmanager
def directory_lock(root: Path) -> Iterator[None]:
    """Exclusive writer lock; a crashed lock requires explicit operator inspection."""
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".writer.lock"
    with lock.open("x", encoding="utf8") as stream:
        stream.write(str(os.getpid()))
    try:
        yield
    finally:
        lock.unlink()
