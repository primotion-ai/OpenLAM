"""Separate full-state resume, model import and external checkpoint storage."""

from __future__ import annotations

import json
import re
from uuid import uuid4
from pathlib import Path


def write_json(path: Path, value: dict) -> None:
    """Publish a receipt only after a complete write."""
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def inspect_checkpoint(path: Path) -> dict:
    """Inspect structure without allocating tensors; never equate this with load acceptance."""
    path = Path(path)
    if path.is_file() and path.suffix == ".safetensors":
        return {
            "format": "safetensors",
            "path": str(path),
            "tensor_load": "not_run",
            "bytes": path.stat().st_size,
        }
    meta = path / "metadata.json"
    complete = path / "COMPLETE"
    if not meta.is_file() or not complete.is_file():
        raise ValueError("Missing completed checkpoint metadata")
    value = json.loads(meta.read_text())
    step = value.get("step")
    if complete.read_text().strip() != str(step):
        raise ValueError("Incomplete checkpoint publication")
    files = list(path.glob("*model_states.pt"))
    if not files or any(p.stat().st_size == 0 for p in files):
        raise ValueError("Missing/empty model state")
    return {**value, "path": str(path), "tensor_load": "not_run"}


def check_identity(stored, current):
    if stored == current:
        return
    migration = json.loads((Path(__file__).resolve().parents[5] / "source_migration.json").read_text())
    if (stored.get("source_sha256") != migration["old"] or current["source_sha256"] != migration["new"]
            or current["recipe"]["family_id"] != "OW25"
            or dict(stored, source_sha256=current["source_sha256"]) != current):
        raise ValueError("Resume source/data/config identity changed")


def verify_shards(path, step, identity):
    meta = json.loads((path / "metadata.json").read_text())
    check_identity(meta["identity"], identity)
    if (meta["format"], meta["step"], meta["optimizer_cursor"]) != ("deepspeed_zero2", step, step):
        raise ValueError(f"Invalid optimizer cursor: {path}")
    n = identity["recipe"]["runtime"]["device_count"]
    models = list(path.glob("*model_states.pt"))
    opts = list(path.glob("*optim_states.pt"))
    ranks = set()
    for opt in opts:
        match = re.search(r"zero_pp_rank_(\d+)_mp_rank_00_optim_states\.pt$", opt.name)
        if match:
            ranks.add(int(match[1]))
    rng = [path / f"rng_rank{i}.pt" for i in range(n)]
    if (len(models) != 1 or len(opts) != n or ranks != set(range(n))
            or any(not p.is_file() or not p.stat().st_size for p in models + opts + rng)):
        raise ValueError(f"Incomplete ZeRO2 or RNG shards: {path}")
    return meta


def publish_latest(root, tag):
    tmp = root / "latest.partial"
    tmp.write_text(tag)
    tmp.replace(root / "latest")


def recover(root, identity):
    """Run under the rank-zero writer lock. Never discard ambiguous committed data."""
    candidates = []
    pending = []
    for path in root.glob("checkpoint_step_*"):
        match = re.fullmatch(r"checkpoint_step_(\d{6,})", path.name)
        if not match or not path.is_dir() or path.is_symlink():
            raise ValueError(f"Unexpected checkpoint entry: {path}")
        step = int(match[1])
        if (path / "COMPLETE").exists():
            inspect_checkpoint(path)
            meta = verify_shards(path, step, identity)
            candidates.append((step, path.name, meta["identity"]["source_sha256"]))
        else:
            if (path / "metadata.json").exists():
                check_identity(json.loads((path / "metadata.json").read_text())["identity"], identity)
            pending.append(path)
    latest = root / "latest"
    if latest.exists() and latest.read_text().strip() not in {tag for _, tag, _ in candidates}:
        raise ValueError("latest refers to a missing or incomplete committed checkpoint")
    for path in pending:
        path.rename(root / f".incomplete-{path.name}-{uuid4().hex}")
    if not candidates:
        return None, None
    _, tag, source = max(candidates)
    publish_latest(root, tag)
    return tag, source


def save(engine, root: Path, step: int, identity: dict, rank: int) -> Path:
    """Save ZeRO2 and every rank RNG, then publish a completion marker."""
    import random

    import numpy as np
    import torch
    import torch.distributed as dist

    tag = f"checkpoint_step_{step:06d}"
    path = root / tag
    # Only rank zero checks existence; other ranks must not race directory creation.
    exists = [path.exists() if rank == 0 else None]
    dist.broadcast_object_list(exists, src=0)
    if exists[0]:
        raise FileExistsError(f"Checkpoint already exists: {path}")
    attempt = [uuid4().hex if rank == 0 else None]
    dist.broadcast_object_list(attempt, src=0)
    staging = root / (".saving-" + attempt[0])
    final = path
    path = staging / tag
    engine.save_checkpoint(
        str(staging),
        tag=tag,
        client_state={"step": step, "identity": identity},
        save_latest=False,
        exclude_frozen_parameters=True,
    )
    torch.save(
        {
            "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(),
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        },
        path / f"rng_rank{rank}.pt",
    )
    dist.barrier()
    if rank == 0:
        write_json(
            path / "metadata.json",
            {
                "format": "deepspeed_zero2",
                "step": step,
                "identity": identity,
                "optimizer_cursor": step,
            },
        )
        verify_shards(path, step, identity)
        (path / "COMPLETE").write_text(str(step))
        path.rename(final)
        publish_latest(root, tag)
        # Some DeepSpeed versions also place auxiliary files in the staging root.
        if not any(staging.iterdir()):
            staging.rmdir()
    dist.barrier()
    return final


def load_checkpoint_file(path: str | Path, map_location=None) -> dict:
    """Load identical tensors with private mappings for modern ZIP checkpoints."""
    import zipfile

    import torch

    return torch.load(
        path,
        map_location=map_location,
        weights_only=False,
        mmap=True if zipfile.is_zipfile(path) else None,
    )


def restore(engine, root: Path, identity: dict, rank: int, *, tag: str | None = None) -> int:
    """Only exact integrated-run identities may resume optimizer and RNG state."""
    import random

    import numpy as np
    import torch

    tag = tag or (root / "latest").read_text().strip()
    if Path(tag).name != tag:
        raise ValueError("Invalid latest checkpoint tag")
    path = root / tag
    meta = inspect_checkpoint(path)
    check_identity(meta["identity"], identity)
    from deepspeed.runtime.checkpoint_engine.torch_checkpoint_engine import TorchCheckpointEngine

    class MappedCheckpointEngine(TorchCheckpointEngine):
        def load(self, path, map_location=None):
            return load_checkpoint_file(path, map_location)

    previous = engine.checkpoint_engine
    if type(previous) is not TorchCheckpointEngine:
        raise ValueError("Mapped resume requires the audited Torch checkpoint backend")
    engine.checkpoint_engine = MappedCheckpointEngine()
    try:
        loaded, state = engine.load_checkpoint(str(root), tag=tag, load_module_strict=True)
    finally:
        engine.checkpoint_engine = previous
    if not loaded or state["step"] != meta["step"] or state["identity"] != meta["identity"]:
        raise ValueError("Incomplete restore")
    rng = torch.load(path / f"rng_rank{rank}.pt", map_location="cpu", weights_only=False)
    torch.set_rng_state(rng["cpu"])
    torch.cuda.set_rng_state(rng["cuda"])
    np.random.set_state(rng["numpy"])
    random.setstate(rng["python"])
    return meta["step"]


def load_model_state(model, path: Path) -> dict:
    """Load legacy ZeRO2 trainable tensors onto the exact foundation, checking every key."""
    import torch

    path = Path(path)
    if path.is_file() and path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path), device="cpu")
    else:
        inspect_checkpoint(path)
        files = list(path.glob("*model_states.pt"))
        if len(files) != 1:
            raise ValueError(
                "Only single-partition ZeRO2 model state is supported; convert other formats explicitly"
            )
        payload = torch.load(files[0], map_location="cpu", weights_only=False, mmap=True)
        state = payload["module"]
    if state and all(k.startswith("model.") for k in state):
        state = {k[6:]: v for k, v in state.items()}
    expected = model.state_dict()
    required = {name for name, p in model.named_parameters() if p.requires_grad}
    unexpected = set(state) - set(expected)
    missing = required - set(state)
    bad = [key for key in set(state) & set(expected) if state[key].shape != expected[key].shape]
    if missing or unexpected or bad:
        raise ValueError(
            f"Checkpoint mismatch missing={sorted(missing)} unexpected={sorted(unexpected)} shapes={bad}"
        )
    # Missing frozen tensors are already materialized from the bound foundation.
    result = model.load_state_dict(state, strict=False)
    if set(result.missing_keys) & required or result.unexpected_keys:
        raise ValueError("Unaccounted state mismatch")
    return {
        "status": "passed",
        "loaded_keys": len(state),
        "foundation_supplied_frozen_keys": result.missing_keys,
    }
