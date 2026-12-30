"""Read-only preflight: resolved configuration and real shared SFT inputs."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "benchmarks/dexjocox/la4096"))
from omegaconf import OmegaConf
from policy_config import composed_policy_config, validate_policy_config
from topology import check_recipe_batch


def check_inputs(cfg):
    from label_stats import validate
    from preflight import check_inputs as check_cached_windows
    from openwam.model.latent_action.layout import ViewLayout

    names = ("DEXJOCO_PREPARED_ROOT", "DEXJOCO_FEATURE_CACHE", "DEXJOCO_FRAME_CACHE",
             "DEXJOCO_LA_LABELS", "OPENWAM_FOUNDATION", "WAN_MODEL_ROOT")
    for name in names:
        if not Path(os.environ[name]).is_dir():
            raise FileNotFoundError(f"{name}: {os.environ[name]}")
    labels = Path(os.environ["DEXJOCO_LA_LABELS"])
    signature = hashlib.sha256((labels / "manifest.json").read_bytes()).hexdigest()
    record = json.loads(Path(os.environ["OPENWAM_LA_FROZEN_STATS"]).read_text())
    validate(record, signature, ViewLayout.from_config(cfg.la))
    # Validate an existing run-local copy too: the trainer prefers it on resume.
    local_stats = Path(os.environ["OPENWAM_RUN_ROOT"]) / "la_normalization.json"
    if local_stats.exists() and json.loads(local_stats.read_text()) != record:
        raise ValueError("Run-local LA statistics differ from the frozen reference")
    foundation = Path(os.environ["OPENWAM_FOUNDATION"])
    if not (foundation / "config.yaml").is_file() or not list(foundation.glob("*.safetensors")):
        raise ValueError("Incomplete Foundation model directory")
    reader, features, packed, cache = check_cached_windows(cfg.la.cameras, allow_receipts=True)
    # Check both boundaries and an example of each missing camera, if present.
    import numpy as np
    import torch
    # A completion marker alone cannot detect removed label files.
    files = {p.name for p in (labels / "episodes").iterdir()}
    for row in reader.rows:
        key = hashlib.sha256(row["tensor"].encode()).hexdigest()[:24]
        if not {key + ".npy", key + ".json"}.issubset(files):
            raise ValueError(f"Missing LA array or receipt for {row['tensor']}")
    if record.get('episodes') != len(reader.rows):
        raise ValueError("LA statistics and training manifest differ in episode count")
    indices = [0, int(reader.ends[0]) - 1, len(reader) - 1]
    for camera in cfg.la.cameras:
        missing = next((i for i, row in enumerate(reader.rows) if camera not in row["videos"]), None)
        if missing is not None:
            indices.append(int(packed.starts[missing]))
    packed.labels = cache
    batch = packed.collate(indices)
    for field, shape in {"action": (32, 82), "proprio": (1, 82), "la_targets": (32, 21504),
                         "la_valid": (32, 3, 2)}.items():
        if tuple(batch[field].shape) != (len(indices), *shape):
            raise ValueError(f"Unexpected {field} shape: {batch[field].shape}")
    for field in ("action", "proprio", "la_targets", "input_latents", "first_frame_latents"):
        if not torch.isfinite(batch[field]).all():
            raise ValueError(f"Non-finite cached values in {field}")
    # Compare actual collated targets against their native per-episode source.
    for index, targets, masks in zip(indices, batch["la_targets"], batch["la_valid"]):
        row, start = reader.locate(index)
        original, _ = cache.get(row, start)
        np.testing.assert_array_equal(targets.numpy(), original)
        present = np.array([c in row['videos'] for c in cfg.la.cameras])
        valid = (start + np.arange(32)[:, None] < row['steps'] - 1) & present
        np.testing.assert_array_equal(masks[..., 0].numpy(), np.broadcast_to(present, (32, 3)))
        np.testing.assert_array_equal(masks[..., 1].numpy(), valid)
        if targets.reshape(32, 3, 7168)[:, ~present].count_nonzero():
            raise ValueError("Nonzero targets for a missing camera")
    print(f"PASS: Foundation, LA statistics, packed inputs and masks for {len(reader.rows)} episodes, {len(reader)} windows")


def check_gpu(cfg):
    import torch
    local = cfg.downstream.gpus
    if torch.cuda.device_count() < local:
        raise RuntimeError(f'Expected at least {local} visible GPUs per node, found {torch.cuda.device_count()}')
    check_recipe_batch(cfg, int(os.environ["WORLD_SIZE"]))


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inspect", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--config-only", action="store_true")
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()
    cfg = composed_policy_config("config")
    summary = validate_policy_config(cfg)
    if args.inspect:
        print(OmegaConf.to_yaml(cfg, resolve=True))
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    print("output=" + os.environ["OPENWAM_RUN_ROOT"])
    if args.check:
        check_inputs(cfg)
    if args.require_gpu:
        check_gpu(cfg)


if __name__ == "__main__":
    main()
