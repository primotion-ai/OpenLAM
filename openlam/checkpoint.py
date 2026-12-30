"""Validate a completed distributed checkpoint against its own training manifest."""
import hashlib
import json
from pathlib import Path


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verify_checkpoint(src, expected):
    """Verify the manifest, every listed file and coverage of the DCP shards."""
    if not (src / "_SUCCESS").is_file():
        raise ValueError("Checkpoint is incomplete")
    manifest = (src / "files.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != expected:
        raise ValueError("Checkpoint manifest checksum mismatch")
    seen = set()
    for entry in json.loads(manifest):
        name = Path(entry["path"])
        if name.is_absolute() or ".." in name.parts or name in seen:
            raise ValueError(f"Invalid checkpoint path: {name}")
        seen.add(name)
        path = src / name
        if (not path.is_file() or path.stat().st_size != entry["bytes"]
                or digest(path) != entry["sha256"]):
            raise ValueError(f"Checkpoint file mismatch: {name}")
    shards = {p.relative_to(src) for p in (src / "shards").rglob("*.distcp")}
    required = {Path("metadata.json"), Path("shards/.metadata"), *shards}
    if not shards or not required <= seen:
        raise ValueError("Checkpoint manifest does not cover the metadata and all DCP shards")
    return json.loads((src / "metadata.json").read_bytes())
