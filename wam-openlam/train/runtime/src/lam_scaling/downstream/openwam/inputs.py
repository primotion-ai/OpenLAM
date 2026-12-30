"""CPU-only source and artifact checks; never starts a model or writes a legacy cache."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import sys
from pathlib import Path

from .configuration import OpenWAMRecipe

ROOT = Path(__file__).resolve().parents[4]


def file_digest(path: Path) -> str:
    """Stream a file digest without loading a weight shard into RAM."""
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_inputs(config: OpenWAMRecipe, root: Path) -> OpenWAMRecipe:
    """Resolve paths relative to the recipe; retain absent baseline teacher fields."""

    def path(value):
        return str((root / value).resolve()) if value else None

    return dataclasses.replace(
        config,
        data=dataclasses.replace(
            config.data,
            cache=path(config.data.cache),
            teacher_cache=path(config.data.teacher_cache),
            validation_cache=path(config.data.validation_cache),
        ),
        assets=dataclasses.replace(
            config.assets,
            foundation=path(config.assets.foundation),
            python=os.path.abspath(root / config.assets.python),
            dependency=path(config.assets.dependency),
            acceptance_receipt=path(config.assets.acceptance_receipt),
            resume_parent=path(config.assets.resume_parent),
        ),
    )


def source_identity(config: OpenWAMRecipe) -> str:
    """Bind integrated Python and the fixed dependency; do not use a mutable Git label alone."""
    files = sorted((ROOT / "src/lam_scaling/downstream/openwam").rglob("*.py")) + sorted(
        (Path(config.assets.dependency) / "openwam").rglob("*.py")
    )
    records = [
        (str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p), file_digest(p))
        for p in files
        if not p.name.startswith("._")
    ]
    return hashlib.sha256(json.dumps(records).encode()).hexdigest()


def inspect_inputs(config: OpenWAMRecipe) -> dict:
    """Check small manifests and source identity. Full weights/GPU acceptance remain separate."""
    paths = {
        "foundation_config": Path(config.assets.foundation) / "config.yaml",
        "cache_manifest": Path(config.data.cache) / "manifest.json",
        "python": Path(config.assets.python),
        "dependency": Path(config.assets.dependency) / "openwam/__init__.py",
    }
    if config.data.validation_cache:
        paths["validation_manifest"] = Path(config.data.validation_cache) / "manifest.json"
    if config.data.teacher_cache:
        paths["teacher_manifest"] = Path(config.data.teacher_cache) / "manifest.json"
    checks = {
        key: {"path": str(p), "status": "passed" if p.is_file() else "failed"}
        for key, p in paths.items()
    }
    for key in ("cache_manifest", "teacher_manifest", "validation_manifest"):
        if key not in paths or not paths[key].is_file():
            continue
        p = paths[key]
        m = json.loads(p.read_text())
        sig = hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()
        ready = (
            "READY"
            if key in {"cache_manifest", "validation_manifest"}
            and config.data.protocol != "libero_full"
            else "LA_READY"
        )
        marker = p.parent / ready
        checks[key]["manifest_sha256"] = file_digest(p)
        checks[key]["published"] = marker.is_file() and marker.read_text().strip() == sig
        if not checks[key]["published"]:
            checks[key]["status"] = "failed"
    return {
        "status": "passed" if all(c["status"] == "passed" for c in checks.values()) else "failed",
        "checks": checks,
        "source_sha256": source_identity(config),
        "weights_tensor_load": "not_run",
        "gpu_acceptance": "not_run",
        "executed": False,
    }


def activate_dependency(config: OpenWAMRecipe) -> None:
    """Use exactly the pinned code copy, only when a runtime operation is requested."""
    root = Path(config.assets.dependency).resolve()
    if "openwam" in sys.modules:
        loaded = Path(sys.modules["openwam"].__file__).resolve()
        if not loaded.is_relative_to(root):
            raise RuntimeError(f"A different OpenWAM is already imported: {loaded}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
