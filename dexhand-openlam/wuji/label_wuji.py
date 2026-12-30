"""Add teacher labels to a cache made by prepare_wuji without reloading the encoder per episode."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open

from openlam.export import digest
from openlam.inference import load_model
from openlam.label import episode_labels, teacher_identity, write_labels

from .dataset import Dataset, under
from .prepare_wuji import load_array
from .profiles import PROFILES


def run(opt):
    raw = json.loads(opt.manifest.read_text())
    cache = json.loads(opt.cache.read_text())
    cameras = PROFILES[opt.profile].cameras
    records = [r for r in raw["episodes"] if r["split"] == "train"]
    rows = [r for r in cache["episodes"] if r["split"] == "train"]
    if raw["cameras"] != list(cameras) or len(records) != len(rows) or not rows:
        raise ValueError("Camera order or training split changed")
    teacher = teacher_identity(opt.weights)
    encoder = None
    for i, (source, row) in enumerate(zip(records, rows, strict=True)):
        rgb, available, indices = [
            under(opt.manifest.parent, Path(source["path"]) / f"{k}.npy")
            for k in ("rgb", "available", "frame_index")
        ]
        with safe_open(under(opt.cache.parent, row["file"]), framework="pt", device="cpu") as f:
            m = f.metadata()
        sha, mask_sha, index_sha = map(digest, (rgb, available, indices))
        if (
            m["episode_sha256"] != sha
            or json.loads(m["cameras"]) != list(cameras)
            or mask_sha != row["camera_availability_sha256"]
            or index_sha != row["source_index_sha256"]
        ):
            raise ValueError(f"Episode {i} differs from its cached input")
        target = opt.cache.parent / "labels" / f"{i}.npz"
        if row["labels"] != f"labels/{i}.npz" or not target.resolve().is_relative_to(
            opt.cache.parent.resolve()
        ):
            raise ValueError("Use a fresh native cache with relative label paths")
        if target.exists():
            with np.load(target, allow_pickle=False) as record:
                if (str(record["weights_sha256"]), int(record["step"]), str(record["tier"])) != (
                    teacher["sha256"],
                    teacher["step"],
                    teacher["tier"],
                ):
                    raise ValueError(f"Episode {i} belongs to another teacher")
            continue
        if encoder is None:
            encoder = load_model(opt.weights, opt.device, encoder_only=True, check=True)
        z, valid = episode_labels(
            encoder,
            load_array(rgb),
            cameras,
            available=load_array(available),
            frame_index=load_array(indices),
            batch_size=opt.batch_size,
        )
        write_labels(
            target,
            z,
            valid,
            cameras,
            teacher=teacher,
            episode_sha256=sha,
            availability_sha256=mask_sha,
            frame_index_sha256=index_sha,
        )
        print(f"Episode {i}: {int(valid.sum())} valid view transitions", flush=True)
    return len(Dataset(opt.cache, opt.profile))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=PROFILES, required=True)
    for name in ("manifest", "cache", "weights"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cuda")
    print("Labeled windows", run(p.parse_args()))


if __name__ == "__main__":
    main()
