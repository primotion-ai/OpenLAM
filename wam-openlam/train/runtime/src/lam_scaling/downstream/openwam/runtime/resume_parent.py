"""Explicit full-state continuation allowing only execution-performance changes."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
from pathlib import Path

from ..configuration import OpenWAMRecipe, _parse
from .checkpoint import inspect_checkpoint, restore


def semantic_recipe(recipe: dict) -> dict:
    """Normalize old defaults, then remove only approved execution-only differences."""
    value = dataclasses.asdict(_parse(recipe, OpenWAMRecipe, "recipe"))
    value.pop("name")
    for key in ("speed_profile", "gradient_checkpointing_layers", "context_padding_multiple"):
        value["runtime"].pop(key)
    for key in ("dependency", "acceptance_receipt", "resume_parent"):
        value["assets"].pop(key)
    return value


def inspect_parent(receipt: str | Path, recipe: dict) -> tuple[Path, dict]:
    """Bind a completed parent to a generated receipt, rejecting changed semantics."""
    audit = json.loads(Path(receipt).read_text())
    path = Path(audit["checkpoint"])
    metadata = path / "metadata.json"
    if hashlib.sha256(metadata.read_bytes()).hexdigest() != audit["metadata_sha256"]:
        raise ValueError("Parent checkpoint metadata changed")
    meta = inspect_checkpoint(path)
    parent_sem = semantic_recipe(meta["identity"]["recipe"])
    current_sem = semantic_recipe(recipe)
    extension = audit.get("training_steps_extension")
    if extension is not None:
        expected = {"from": 20000, "to": 30000, "lr_decay_steps": 20000}
        if extension != expected:
            raise ValueError("Unapproved training-budget extension")
        pr, cr = parent_sem["runtime"], current_sem["runtime"]
        if not (
            pr["training_steps"] == expected["from"]
            and (pr.get("lr_decay_steps") or pr["training_steps"]) == expected["lr_decay_steps"]
            and cr["training_steps"] == expected["to"]
            and cr["lr_decay_steps"] == expected["lr_decay_steps"]
        ):
            raise ValueError("Continuation must preserve the original20k LR curve")
        cr["training_steps"] = pr["training_steps"]
        cr["lr_decay_steps"] = pr["lr_decay_steps"]
    if parent_sem != current_sem:
        raise ValueError("Parent model/data/objective/batch/schedule changed")
    for name, item in audit["files"].items():
        if Path(name).name != name or (path / name).stat().st_size != item["bytes"]:
            raise ValueError("Parent checkpoint file changed")
    for name, signature in audit.get("file_signatures", {}).items():
        if Path(name).name != name:
            raise ValueError("Invalid parent file name")
        s = (path / name).stat()
        if [s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns] != signature:
            raise ValueError("Parent bytes changed since CPU integrity verification")
    if meta["step"] != audit["step"]:
        raise ValueError("Parent checkpoint step changed")
    return path, meta


def restore_parent(engine, receipt: str, identity: dict, rank: int) -> int:
    """Restore weights, optimizer, RNG and draw cursor under a new explicit lineage."""
    path, meta = inspect_parent(receipt, identity["recipe"])
    parent = meta["identity"]
    for key in ("cache_signature", "foundation_files", "foundation_config"):
        if parent[key] != identity[key]:
            raise ValueError(f"Parent {key} changed")
    parent_checks = copy.deepcopy(parent["input_contract"])
    current_checks = copy.deepcopy(identity["input_contract"])
    parent_checks.pop("dependency", None)
    current_checks.pop("dependency", None)
    if current_checks != parent_checks:
        raise ValueError("Parent input contract changed")
    step = restore(engine, path.parent, parent, rank, tag=path.name)
    if engine.global_steps != step:
        raise ValueError("Parent optimizer cursor changed")
    return step
