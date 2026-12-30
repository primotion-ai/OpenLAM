"""Real gap16 endpoints; never synthesize from gap4 labels."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .legacy_la import contract as old_contract
from .legacy_tail import OfficialCachedWindows
from .legacy_video import digest


def contract(root, ready=True):
    (m, sig) = old_contract(root)
    if m["gap"] != 16 or m["la_blocks"] != 2:
        raise ValueError("Expected gap16 labels")
    if ready and (Path(root) / "LA_READY").read_text() != sig:
        raise ValueError("Incomplete gap16 cache")
    return (m, sig)


def pack(raw, start, length, gap=16):
    blocks = 32 // gap
    if not (raw.shape == (max(0, length - gap), 2, 7, 128)):
        raise ValueError(
            "legacy_gap cache contract failed: raw.shape == (max(0, length - gap), 2, 7, 128)"
        )
    target = torch.zeros(blocks, 2688, dtype=torch.float32)
    valid = torch.zeros_like(target, dtype=torch.bool)
    for j in range(blocks):
        t = start + j * gap
        if t + gap < length:
            target[j, :1792] = raw[t].reshape(1792)
            valid[j, :1792] = True
    return (target, valid)


def validate(x, r, sig):
    z = x["la_gap16"]
    if x["record"] != r or x["signature"] != sig:
        raise ValueError("Stale gap16 episode")
    if (
        z.shape != (max(0, r["length"] - 16), 2, 7, 128)
        or z.dtype != torch.float32
        or (not torch.isfinite(z).all())
    ):
        raise ValueError("Bad gap16 values")


class Windows(OfficialCachedWindows):
    def __init__(self, root=None, gap=16, la_cache=None):
        super().__init__(root)
        self.gap = gap
        if gap not in (4, 16):
            raise ValueError(gap)
        self.official_signature = self.signature
        self.endpoints = np.cumsum([r["length"] for r in self.rows])
        if gap == 16:
            self.la_root = Path(la_cache)
            (self.lam, self.lasig) = contract(la_cache)
            if self.lam["video_signature"] != self.manifest["video_signature"]:
                raise ValueError("Video mismatch")
            if self.lam["source_gap4_manifest"] != self.manifest["la_signature"]:
                raise ValueError("Teacher/source mismatch")
            self.larows = {(r["suite"], r["episode"]): r for r in self.lam["records"]}
            for r in self.rows:
                if not (self.larows[r["root"], r["episode"]]["length"] == r["length"]):
                    raise ValueError(
                        "legacy_gap cache contract failed: self.larows[r['root'], r['episode']]['length'] == r['length']"
                    )
            self.manifest = dict(self.manifest, la_signature=self.lasig)
            self.signature = digest(dict(official=self.official_signature, la=self.lasig, gap=gap))

    @lru_cache(maxsize=8)
    def labels(self, ri):
        row = self.rows[ri]
        r = self.larows[row["root"], row["episode"]]
        x = torch.load(self.la_root / r["file"], map_location="cpu", weights_only=False, mmap=True)
        validate(x, r, self.lasig)
        return x["la_gap16"]

    def __getitem__(self, i):
        sample = super().__getitem__(i)
        if self.gap == 4:
            return sample
        ri = int(np.searchsorted(self.endpoints, i, side="right"))
        start = int(i - (self.endpoints[ri - 1] if ri else 0))
        (z, mask) = pack(self.labels(ri), start, self.rows[ri]["length"])
        return dict(sample, la_targets=z, la_valid=mask)

    @lru_cache(maxsize=8)
    def tail(self, ri):
        from .legacy_tail import validate as validate_tail

        r = self.rows[ri]
        x = torch.load(self.root / r["file"], map_location="cpu", weights_only=False)
        validate_tail(x, r, self.official_signature)
        return x
