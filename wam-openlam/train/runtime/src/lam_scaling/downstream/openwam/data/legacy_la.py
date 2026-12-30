"""Read-only raw pre-VQ LIBERO targets, keyed by physical episode and frame."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F

from .legacy_video import LiberoVideoWindows, digest


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def contract(cache):
    cache = Path(cache)
    m = json.loads((cache / "manifest.json").read_text())
    sig = digest(m)
    if (cache / "SIGNATURE").read_text() != sig:
        raise ValueError("LA manifest changed")
    if file_sha(Path(m["checkpoint"]) / "metadata.json") != m["metadata_sha256"]:
        raise ValueError("B0 metadata changed")
    if (Path(m["video_cache"]) / "VIDEO_READY").read_text() != m["video_signature"]:
        raise ValueError("Video signature changed")
    for p, sha in m["source_episode_metadata"].items():
        if file_sha(Path(m["source"]) / p) != sha:
            raise ValueError("Source episode metadata changed")
    return (m, sig)


def pack_window(raw, start):
    z = raw[start + torch.arange(8) * 4]
    if z.shape != (8, 2, 7, 128):
        raise ValueError("LA window does not cover all 8 blocks")
    real = z.reshape(8, 1792)
    target = F.pad(real, (0, 896))
    valid = torch.zeros((8, 2688), dtype=torch.bool)
    valid[:, :1792] = True
    return (target, valid)


def validate(x, r, sig):
    if x["record"] != r or x["signature"] != sig:
        raise ValueError("Stale LA episode")
    z = x["la_gap4"]
    if (
        z.shape != (r["length"] - 4, 2, 7, 128)
        or z.dtype != torch.float32
        or (not torch.isfinite(z).all())
    ):
        raise ValueError("Invalid LA tensor")
    if any((z[:, v].std() < 1e-09 for v in range(2))):
        raise ValueError("Degenerate B0 labels")


class LiberoLAWindows(LiberoVideoWindows):
    def __init__(self, la_root=None, suite=None, require_ready=True):
        self.la_root = Path(la_root)
        (self.la_manifest, self.la_signature) = contract(la_root)
        if require_ready and (self.la_root / "LA_READY").read_text() != self.la_signature:
            raise ValueError("LA cache not complete")
        super().__init__(self.la_manifest["video_cache"], suite=suite)
        self.la_rows = {(r["suite"], r["episode"]): r for r in self.la_manifest["records"]}

    @lru_cache(maxsize=8)
    def la_episode(self, suite, episode):
        r = self.la_rows[suite, episode]
        x = torch.load(self.la_root / r["file"], map_location="cpu", weights_only=False)
        validate(x, r, self.la_signature)
        return x["la_gap4"]

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        (ri, wi) = map(int, self.index[index])
        r = self.rows[ri]
        z = self.la_episode(r["root"], r["episode"])
        (target, valid) = pack_window(z, r["starts"][wi])
        return dict(**sample, la_targets=target, la_valid=valid)
