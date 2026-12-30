from policy_config import composed_policy_config
"""Cheap per-node validation before training."""
import os
import sys
from pathlib import Path

from la_data import LabelCache
from policy_config import validate_policy_config
from topology import check_recipe_batch


def check_inputs(cameras, allow_receipts):
    from openwam.model.latent_action.layout import ViewLayout
    sys.path.insert(0, str(Path(os.environ["DEXJOCO_BASE_ROOT"]) / "scripts"))
    from stage_io import data_reader
    from feature_cache import FeatureCache
    from packed_faas82 import PackedWindows

    reader = data_reader()
    features = FeatureCache(os.environ["DEXJOCO_FEATURE_CACHE"], reader)
    try:
        packed = PackedWindows(reader, features, Path(os.environ["DEXJOCO_FRAME_CACHE"]))
        first = features.path / "video/000000.safetensors"
        if first.exists() and not os.access(first, os.R_OK):
            raise PermissionError(f"Read access required for cached video features: {first}")
        for index in (0, len(packed) - 1):
            row, _ = reader.locate(index)
            features.get(index, row["prompt"])
    except OSError as exc:
        raise RuntimeError(f"Cannot read a training cache with job UID {os.geteuid()}: {exc}") from exc
    labels = LabelCache(os.environ["DEXJOCO_LA_LABELS"], reader, ViewLayout(cameras), allow_receipts=allow_receipts)
    for row in (reader.rows[0], reader.rows[-1]):
        labels.get(row, 0)
        _, mask = labels.get(row, row["steps"] - 1)
        if mask[..., 1].any():
            raise ValueError("Final observation has no next-frame LA label")
    return reader, features, packed, labels


def main():
    import torch
    from omegaconf import OmegaConf
    cfg = composed_policy_config(*sys.argv[1:])
    validate_policy_config(cfg)
    world = int(os.environ["WORLD_SIZE"])
    check_recipe_batch(cfg, world)
    if torch.cuda.device_count() < cfg.downstream.gpus:
        raise RuntimeError("Not enough visible GPUs per node")
    check_inputs(cfg.la.cameras, cfg.la.get("normalization") == "train_moments_v1")
    print("Verified training caches, labels, sample windows, policy config and topology", flush=True)


if __name__ == "__main__":
    main()
