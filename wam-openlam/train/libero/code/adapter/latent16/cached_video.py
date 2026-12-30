"""Consume only a published multiview LIBERO cache with the current training inputs."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from openwam.dataloader.libero import LiberoDataset

import hashlib
VIDEO_SHAPE = (48, 3, 24, 20)
def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class NumericLiberoDataset(LiberoDataset):
    def _decode_window_video(self, *args, **kwargs):
        # The base reader still computes the original video mask, prompt, actions and proprio.
        if self._color_jitter is not None:
            raise ValueError("Cached LIBERO video requires disabled color jitter")
        return []


class VideoCache:
    def __init__(self, root, windows):
        root = Path(root)
        manifest = json.loads((root / "manifest.json").read_text())
        done = json.loads((root / "_SUCCESS.json").read_text())
        if (done["contract_sha256"] != digest(manifest)
                or (done["records"], done["samples"]) != (1693, windows)):
            raise ValueError(f"LIBERO video cache incompatible or incomplete: {root}")
        self.signature = done["contract_sha256"]
        self.root = root

    def window(self, record, start):
        key = digest({k: record[k] for k in ("variant", "episode_id", "length")})
        path = self.root / "windows" / key[:2] / (key + ".npy")
        return torch.from_numpy(self._array(path, record["length"])[start].copy()).view(torch.bfloat16)

    @staticmethod
    @lru_cache(maxsize=16)
    def _array(path, length):
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.shape != (length, *VIDEO_SHAPE) or array.dtype != np.uint16:
            raise ValueError(f"Invalid cached video shape or dtype: {path}")
        return array
