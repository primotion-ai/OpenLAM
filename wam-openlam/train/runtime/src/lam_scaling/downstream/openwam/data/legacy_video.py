"""Read-only legacy video/action/text caches; no teacher or extraction imports."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def text_key(value):
    return hashlib.sha256(value.encode()).hexdigest()


LAYOUT = ["observation.images.image", "observation.images.image2", None]
KEYS = ("actions", "action_is_pad", "proprio", "proprio_mask")


def load_manifest(cache):
    cache = Path(cache)
    m = json.loads((cache / "manifest.json").read_text())
    sig = digest(m)
    if (cache / "SIGNATURE").read_text() != sig:
        raise ValueError("Manifest changed")
    return (m, sig)


def video_path(cache, record):
    return Path(cache) / "video_shards" / Path(record["file"]).relative_to("shards")


class LiberoVideoWindows(torch.utils.data.Dataset):
    """Actual training-input cache reader, with optional suite filtering.

    This supplies video/action/state/text. LA must be added before three-stream
    V1 training; no fabricated LA tensor or joint READY is produced here.
    """

    def __init__(self, root=None, suite=None, require_ready=True):
        self.root = Path(root)
        (self.manifest, self.signature) = load_manifest(root)
        if require_ready and (self.root / "VIDEO_READY").read_text() != self.signature:
            raise ValueError("Video cache is incomplete")
        self.rows = [r for r in self.manifest["records"] if suite is None or r["root"] == suite]
        self.index = np.asarray(
            [(i, j) for (i, r) in enumerate(self.rows) for j in range(len(r["starts"]))],
            dtype=np.int32,
        )

    def __len__(self):
        return len(self.index)

    @lru_cache(maxsize=8)
    def shard(self, i):
        r = self.rows[i]
        x = torch.load(video_path(self.root, r), map_location="cpu", weights_only=False)
        if x["signature"] != self.signature or x["record"] != r:
            raise ValueError("Stale video shard")
        return x

    @lru_cache(maxsize=40)
    def text(self, prompt):
        x = torch.load(
            self.root / "text" / f"{text_key(prompt)}.pt", map_location="cpu", weights_only=False
        )
        if x["signature"] != self.signature or x["prompt"] != prompt:
            raise ValueError("Stale text embedding")
        return x["context"]

    def __getitem__(self, index):
        (ri, wi) = map(int, self.index[index])
        x = self.shard(ri)
        return {
            **{k: x[k][wi] for k in ("input_latents", *KEYS)},
            "context": self.text(self.rows[ri]["prompt"]),
        }
