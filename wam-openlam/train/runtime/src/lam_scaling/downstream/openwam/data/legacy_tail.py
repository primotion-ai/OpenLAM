"""Official tail routing over frozen full windows and tail shards."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from openwam.model.architectures.utils.common import downsample_video_mask_to_latent

from .legacy_la import LiberoLAWindows
from .legacy_video import digest

FIELDS = (
    "input_latents",
    "actions",
    "action_is_pad",
    "proprio",
    "proprio_mask",
    "video_is_pad",
    "la_targets",
    "la_valid",
)


def contract(root=None):
    root = Path(root)
    m = json.loads((root / "manifest.json").read_text())
    sig = digest(m)
    if not ((root / "SIGNATURE").read_text() == sig):
        raise ValueError(
            "legacy_tail cache contract failed: (root / 'SIGNATURE').read_text() == sig"
        )
    if not ((Path(m["video_cache"]) / "SIGNATURE").read_text() == m["video_signature"]):
        raise ValueError(
            "legacy_tail cache contract failed: (Path(m['video_cache']) / 'SIGNATURE').read_text() == m['video_signature']"
        )
    if not ((Path(m["la_cache"]) / "SIGNATURE").read_text() == m["la_signature"]):
        raise ValueError(
            "legacy_tail cache contract failed: (Path(m['la_cache']) / 'SIGNATURE').read_text() == m['la_signature']"
        )
    return (m, sig)


def la_window_batch(z, starts):
    indices = torch.tensor(starts)[:, None] + 4 * torch.arange(8)[None, :]
    real = indices < z.shape[0]
    packed = z[indices.clamp(max=z.shape[0] - 1)].reshape(len(starts), 8, 1792)
    target = torch.zeros(len(starts), 8, 2688, dtype=z.dtype)
    valid = torch.zeros_like(target, dtype=torch.bool)
    target[..., :1792] = packed.masked_fill(~real[..., None], 0)
    valid[..., :1792] = real[..., None]
    return (target, valid)


def validate(x, r, sig):
    if not (x["record"] == r and x["signature"] == sig):
        raise ValueError(
            "legacy_tail cache contract failed: x['record'] == r and x['signature'] == sig"
        )
    n = len(r["starts"])
    if not (x["input_latents"].shape == (n, 48, 3, 24, 20)):
        raise ValueError(
            "legacy_tail cache contract failed: x['input_latents'].shape == (n, 48, 3, 24, 20)"
        )
    if not (x["input_latents"].dtype == torch.bfloat16):
        raise ValueError(
            "legacy_tail cache contract failed: x['input_latents'].dtype == torch.bfloat16"
        )
    for k in ("input_latents", "actions", "proprio", "la_targets"):
        if not (torch.isfinite(x[k]).all()):
            raise ValueError(k)
    if not (x["actions"].shape == (n, 32, 80) and x["la_targets"].shape == (n, 8, 2688)):
        raise ValueError(
            "legacy_tail cache contract failed: x['actions'].shape == (n, 32, 80) and x['la_targets'].shape == (n, 8, 2688)"
        )
    remaining = torch.tensor(r["length"]) - torch.tensor(r["starts"])
    expected_video = torch.arange(9)[None, :] * 4 < remaining[:, None]
    if not (torch.equal(x["video_mask"], expected_video)):
        raise ValueError(
            "legacy_tail cache contract failed: torch.equal(x['video_mask'], expected_video)"
        )
    if not (torch.equal(x["video_is_pad"], downsample_video_mask_to_latent(~expected_video))):
        raise ValueError(
            "legacy_tail cache contract failed: torch.equal(x['video_is_pad'], downsample_video_mask_to_latent(~expected_video))"
        )
    action_valid = torch.zeros(n, 32, 80, dtype=torch.bool)
    action_valid[:, :, :10] = (torch.arange(32)[None, :] < remaining[:, None])[..., None]
    if not (torch.equal(~x["action_is_pad"], action_valid)):
        raise ValueError(
            "legacy_tail cache contract failed: torch.equal(~x['action_is_pad'], action_valid)"
        )
    la_valid = torch.zeros(n, 8, 2688, dtype=torch.bool)
    la_valid[:, :, :1792] = ((torch.arange(8)[None, :] + 1) * 4 < remaining[:, None])[..., None]
    if not (torch.equal(x["la_valid"], la_valid)):
        raise ValueError("legacy_tail cache contract failed: torch.equal(x['la_valid'], la_valid)")
    if not (x["la_targets"][~la_valid].count_nonzero() == 0):
        raise ValueError(
            "legacy_tail cache contract failed: x['la_targets'][~la_valid].count_nonzero() == 0"
        )


class OfficialCachedWindows(torch.utils.data.Dataset):
    """Official index order; old full-window shards plus new tail shards."""

    def __init__(self, root=None, require_ready=True):
        self.root = Path(root)
        (self.manifest, self.signature) = contract(root)
        if require_ready:
            if not ((self.root / "READY").read_text() == self.signature):
                raise ValueError(
                    "legacy_tail cache contract failed: (self.root / 'READY').read_text() == self.signature"
                )
        self.full = LiberoLAWindows(self.manifest["la_cache"])
        self.rows = self.manifest["records"]
        fullmap = {
            (r["root"], r["episode"], s): i
            for (i, (ri, wi)) in enumerate(self.full.index)
            for r in [self.full.rows[ri]]
            for s in [r["starts"][wi]]
        }
        route = []
        for ri, r in enumerate(self.rows):
            for s in range(r["length"]):
                route.append(
                    (0, fullmap[r["root"], r["episode"], s])
                    if s < r["length"] - 32
                    else (ri + 1, s - (r["length"] - 32))
                )
        self.route = np.asarray(route, dtype=np.int32)
        if not (len(self.route) == 273465):
            raise ValueError("legacy_tail cache contract failed: len(self.route) == 273465")

    def __len__(self):
        return len(self.route)

    @lru_cache(maxsize=8)
    def tail(self, ri):
        r = self.rows[ri]
        x = torch.load(self.root / r["file"], map_location="cpu", weights_only=False)
        validate(x, r, self.signature)
        return x

    def __getitem__(self, i):
        (ri, j) = map(int, self.route[i])
        if ri == 0:
            return dict(**self.full[j], video_is_pad=torch.zeros(2, dtype=torch.bool))
        x = self.tail(ri - 1)
        return dict(
            **{k: x[k][j] for k in FIELDS}, context=self.full.text(self.rows[ri - 1]["prompt"])
        )
