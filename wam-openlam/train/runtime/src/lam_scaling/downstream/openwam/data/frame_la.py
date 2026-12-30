"""Pure LA2 frame-window geometry; no cache generation or invented terminal pairs."""

import hashlib
import json
from pathlib import Path

import numpy as np


def pack_frame_la(raw: np.ndarray, start: int, length: int, pair_gap: int) -> tuple:
    """Take 32 consecutive starts from dense per-frame B0 targets.

    ``raw[t]`` is the three-camera B0 encoding of frames ``t`` and
    ``t + pair_gap``. Pair gap is independent of the sampling stride (always1)
    and the video observation stride (still4). Returned shapes are [32,2688]
    float32 and [32,1] bool. Out-of-episode targets stay zero/false.
    """
    if pair_gap not in (1, 4) or length < 1 or not 0 <= start < length:
        raise ValueError("Invalid LA2 frame-window identity")
    if raw.shape != (max(length - pair_gap, 0), 3, 7, 128) or raw.dtype != np.float32:
        raise ValueError("LA2 requires dense teacher [T-gap,3,7,128] float32 labels")
    starts = start + np.arange(32)
    valid = starts + pair_gap < length
    target = np.zeros((32, 2688), dtype=np.float32)
    target[valid] = raw[starts[valid]].reshape(-1, 2688)
    if not np.isfinite(target).all():
        raise ValueError("Nonfinite LA2 target")
    return target, valid[:, None]


class FrameLADataset:
    """Wrap unchanged native visual/action samples with published gap1 B0 targets."""

    def __init__(self, base, teacher_root: str, split: str, teacher=None):
        self.base = base
        self.rows, self.cum = base.rows, base.cum
        self.root = Path(teacher_root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        m = self.manifest
        signature = hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()
        if (self.root / "LA_READY").read_text().strip() != signature:
            raise ValueError("LA2 labels are incomplete or manifest changed")
        schemas = {
            "openwam_b0_frame_la_v1": "raw_pre_vq",
            "openwam_v5_frame_la_v1": "posterior_mean",
        }
        expected = teacher.representation if teacher else "raw_pre_vq"
        if (
            m["schema"] not in schemas
            or m["representation"] != schemas[m["schema"]]
            or m["representation"] != expected
            or type(m["teacher_step"]) is not int or m["teacher_step"] < 0
            or (teacher is not None and m["teacher_step"] != teacher.step)
            or (m["gap"], m["start_stride"]) != (1, 1)
        ):
            raise ValueError("Wrong LA2 teacher or time semantics")
        if (
            m["cohort_manifest_sha256"][split]
            != hashlib.sha256((base.root / "manifest.json").read_bytes()).hexdigest()
        ):
            raise ValueError("LA2 labels and policy cohort differ")
        selected = [r for r in m["records"] if r["split"] == split]
        self.index = {(r["repo"], r["episode"]): r for r in selected}
        if len(self.index) != len(selected) or set(self.index) != {
            (r["repo"], r["episode"]) for r in self.rows
        }:
            raise ValueError("LA2 labels do not exactly cover the requested split")
        self.signature = signature
        self.checked = set()

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        import torch

        item = self.base[index]
        ri = int(np.searchsorted(self.cum, index, side="right") - 1)
        row = self.rows[ri]
        label = self.index[(row["repo"], row["episode"])]
        if label["length"] != row["length"]:
            raise ValueError("LA2 episode length changed")
        start = int(index - self.cum[ri])
        path = self.root / label["file"]
        from .legacy_robocasa import cache_path
        tensor_path = cache_path(path.readlink()) if path.is_symlink() and path.readlink().is_absolute() else path
        if label["file"] not in self.checked:
            receipt = json.loads(path.with_suffix(".json").read_text())
            if receipt["signature"] != self.signature or receipt["record"] != label:
                raise ValueError("Stale LA2 episode receipt")
            h = hashlib.sha256()
            with tensor_path.open("rb") as stream:
                for block in iter(lambda: stream.read(8 << 20), b""):
                    h.update(block)
            if h.hexdigest() != receipt["sha256"]:
                raise ValueError("LA2 episode bytes changed")
            self.checked.add(label["file"])
        raw = self.base.mmap(tensor_path)
        target, valid = pack_frame_la(raw, start, row["length"], 1)
        return {
            **item,
            "la_targets": torch.from_numpy(target),
            "la_valid": torch.from_numpy(valid),
        }
