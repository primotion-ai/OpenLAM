"""Native OpenWAM windows. Baseline and LA reuse identical action, video and text tensors."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from openlam.export import digest

from .normalization import checksum, fit
from .profiles import PROFILES
from .targets import targets


def under(root, name):
    p = (root / name).resolve(strict=True)
    if not p.is_relative_to(root.resolve()) or not p.is_file():
        raise ValueError("Use local files below the manifest root")
    return p


def check_sample(sample, dim):
    shapes = {
        "input_latents": (48, 3, 24, 20),
        "actions": (32, dim),
        "action_is_pad": (32, dim),
        "proprio": (dim,),
        "proprio_mask": (1, dim),
        "video_is_pad": (2,),
    }
    if set(sample) != set(shapes) | {"context"}:
        raise ValueError("Missing or unexpected OpenWAM window field")
    for k, expected in shapes.items():
        if tuple(sample[k].shape) != expected:
            raise ValueError(f"{k} must be {expected}")
    context = sample["context"]
    if context.ndim != 2 or not 0 < len(context) <= 512 or context.shape[1] != 4096:
        raise ValueError("Use unpadded [L,4096] text embeddings")
    for k, x in sample.items():
        if k.endswith(("_is_pad", "_mask")):
            if x.dtype != torch.bool:
                raise ValueError("Expected boolean " + k)
        elif not x.is_floating_point() or not torch.isfinite(x).all():
            raise ValueError("Expected finite floating-point values for " + k)
    if sample["action_is_pad"].all():
        raise ValueError("Window has no valid action")
    return sample


def save_episode(path, windows, starts, *, profile, episode_sha256):
    """Pack a sequence of native windows for ONE instruction and ONE episode."""
    spec = PROFILES[profile]
    rows = [check_sample(s, spec.action_dim) for s in windows]
    offsets = torch.as_tensor(starts, dtype=torch.int64)
    if (
        not rows
        or offsets.shape != (len(rows),)
        or torch.any(offsets < 0)
        or len(torch.unique(offsets)) != len(rows)
    ):
        raise ValueError("Require one distinct start frame per window")
    context = rows[0]["context"]
    if not all(torch.equal(r["context"], context) for r in rows):
        raise ValueError("Group native windows by episode and instruction")
    arrays = {
        k: torch.stack([x[k] for x in rows]).contiguous().cpu() for k in rows[0] if k != "context"
    }
    arrays.update(context=context.contiguous().cpu(), starts=offsets.cpu())
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    save_file(
        arrays,
        str(path),
        metadata={
            "episode_sha256": episode_sha256,
            "cameras": json.dumps(list(spec.cameras)),
            "action_dim": str(spec.action_dim),
        },
    )


@lru_cache(maxsize=2)
def cached_labels(path):
    with np.load(path, allow_pickle=False) as z:
        return z["labels"], z["valid"]


class Dataset(torch.utils.data.Dataset):
    """One manifest row per episode. Check the identity before pairing labels and actions."""

    def __init__(self, path, profile, *, baseline=False):
        self.spec = PROFILES[profile]
        self.profile = profile
        self.baseline = baseline
        self.teacher = None
        self.rows = []
        self.windows = []
        self.path = Path(path)
        manifest = json.loads(self.path.read_text())
        seen = set()
        signature = []
        if any(r["split"] not in ("train", "val", "test") for r in manifest["episodes"]):
            raise ValueError("Unknown episode split")
        paths = [r["file"] for r in manifest["episodes"]]
        if len(paths) != len(set(paths)):
            raise ValueError("Duplicate episode across splits")
        for r in manifest["episodes"]:
            if r["split"] != "train":
                continue
            f = under(self.path.parent, r["file"])
            with safe_open(f, framework="pt", device="cpu") as handle:
                meta = handle.metadata()
                if (
                    json.loads(meta["cameras"]) != list(self.spec.cameras)
                    or int(meta["action_dim"]) != self.spec.action_dim
                ):
                    raise ValueError("Native camera order or action layout differs from profile")
                offsets = handle.get_tensor("starts")
                if (
                    offsets.ndim != 1
                    or offsets.dtype != torch.int64
                    or not len(offsets)
                    or len(torch.unique(offsets)) != len(offsets)
                    or offsets.min() < 0
                ):
                    raise ValueError("Invalid native start frames")
                for k in handle.keys():
                    if k != "context" and handle.get_slice(k).get_shape()[0] != len(offsets):
                        raise ValueError(f"Window count mismatch in {k}")
            ident = meta["episode_sha256"]
            if ident in seen:
                raise ValueError("Duplicate episode in train split")
            seen.add(ident)
            row = dict(file=f, tensor=ident, split="train")
            if not baseline:
                label_path = under(self.path.parent, r["labels"])
                with np.load(label_path, allow_pickle=False) as z:
                    if str(z["episode_sha256"]) != ident or list(z["cameras"]) != list(
                        self.spec.cameras
                    ):
                        raise ValueError("Episode or camera order does not match teacher labels")
                    for source, key in (
                        ("camera_availability_sha256", "availability_sha256"),
                        ("source_index_sha256", "frame_index_sha256"),
                    ):
                        if source in r and (key not in z or str(z[key]) != r[source]):
                            raise ValueError("Source availability or frame index changed")
                    teacher = dict(
                        tier=str(z["tier"]), step=int(z["step"]), sha256=str(z["weights_sha256"])
                    )
                    if self.teacher is None:
                        self.teacher = teacher
                    if teacher != self.teacher:
                        raise ValueError("Mixed teacher checkpoints")
                    valid = z["valid"]
                    if (
                        valid.ndim != 2
                        or valid.shape[1] != len(self.spec.cameras)
                        or valid.dtype != np.bool_
                        or int(offsets.max()) > len(valid)
                    ):
                        raise ValueError("Wrong teacher mask width or offset")
                row["labels"] = label_path
                signature.append([ident, digest(label_path)])
            self.windows.extend((len(self.rows), i, t) for i, t in enumerate(offsets.tolist()))
            self.rows.append(row)
        if not self.windows:
            raise ValueError("No training windows")
        self.signature = checksum(signature) if signature else None

    def __len__(self):
        return len(self.windows)

    @staticmethod
    def episode(row):
        return cached_labels(row["labels"])

    def stats(self):
        if self.baseline:
            raise ValueError("Baselines do not fit LA moments")
        record = fit(self, self.rows, self.spec.layout)
        return {**record, "sha256": checksum(record)}

    def __getitem__(self, i):
        ep, idx, t = self.windows[i]
        row = self.rows[ep]
        with safe_open(row["file"], framework="pt", device="cpu") as f:
            sample = {
                k: f.get_slice(k)[idx : idx + 1][0]
                for k in f.keys()
                if k not in ("starts", "context")
            }
            sample["context"] = f.get_tensor("context")
        check_sample(sample, self.spec.action_dim)
        if not self.baseline:
            sample["la_targets"], sample["la_valid"] = targets(
                *self.episode(row), t, dex_tail=self.profile.startswith("dexjocox")
            )
        return sample


def from_prepared(inputs):
    """Adapt one item from a native architecture.prepare_inputs([sample]) call."""
    if inputs["actions"].shape[0] != 1:
        raise ValueError("Prepare a single window")
    seq = int(inputs["seq_lens"][0])
    result = {
        k: inputs[k][0].detach().contiguous().cpu()
        for k in (
            "input_latents",
            "actions",
            "proprio",
            "proprio_mask",
            "action_is_pad",
            "video_is_pad",
        )
    }
    result["context"] = inputs["context"][0, :seq].detach().contiguous().cpu()
    return check_sample(result, result["actions"].shape[1])
