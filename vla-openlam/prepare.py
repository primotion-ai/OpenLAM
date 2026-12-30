"""Prepare train statistics and optional frozen LA targets for one synchronized dataset."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from openlam.export import digest
from openlam.inference import encode_views, load_model
from openlam.label import resize_rgb, teacher_identity

from .episodes import (
    CAMERAS,
    array,
    read_manifest,
    read_stats,
    source_identity,
    training_stats,
)


def label_camera(teacher, frames, dest, batch):
    """Use the bicubic teacher transform. Policy images use a different letterbox transform."""
    out = np.lib.format.open_memmap(
        dest, mode="w+", dtype=np.float32, shape=(len(frames) - 1, 7, 1024)
    )
    for start in range(0, len(out), batch):
        end = min(start + batch, len(out))
        x = resize_rgb(frames[start : end + 1])
        pairs = torch.stack([x[:-1], x[1:]], dim=1)[:, None].to(next(teacher.parameters()).device)
        la = encode_views(teacher, pairs)[:, 0]
        if not torch.isfinite(la).all():
            raise FloatingPointError(f"{dest.name} at {start}")
        out[start:end] = la.cpu().numpy()
    out.flush()


def prepare(manifest, output, weights=None, *, batch=8, device="cpu", stats=None):
    _, records = read_manifest(manifest)
    if batch < 1:
        raise ValueError("Positive batch size required")
    output.mkdir(exist_ok=False, parents=True)
    norm = training_stats(records) if stats is None else json.loads(stats.read_text())
    (output / "norm_stats.json").write_text(json.dumps(norm, indent=2, allow_nan=False))
    read_stats(output / "norm_stats.json")
    source_data = source_identity(manifest, records)
    (output / "data.json").write_text(json.dumps(source_data, indent=2))
    if weights is None:
        return
    teacher = load_model(weights, device, encoder_only=True, check=True)
    settings = teacher_identity(weights)
    index = {
        "teacher": {k: settings[k] for k in ("tier", "step", "sha256")},
        "manifest_sha256": digest(manifest),
        "cameras": list(CAMERAS),
        "episodes": [],
    }
    for i, (path, _) in enumerate(records):
        root = output / "labels" / str(i)
        root.mkdir(parents=True)
        row = {}
        for name in CAMERAS:
            source = path / (name + ".npy")
            dest = root / source.name
            label_camera(teacher, array(source), dest, batch)
            row[name] = {"source": source_data["episodes"][i][name], "labels": digest(dest)}
        index["episodes"].append(row)
        print(f"Labeled {i + 1}/{len(records)}", flush=True)
    (output / "labels/index.json").write_text(json.dumps(index, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--weights", type=Path, help="Omit to prepare a pure baseline")
    p.add_argument("--stats", type=Path, help="Reuse fixed train-split statistics")
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=8)
    a = p.parse_args()
    prepare(**vars(a))


if __name__ == "__main__":
    main()
