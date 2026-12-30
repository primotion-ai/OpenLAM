"""Human300 8100/900 split; native action/state semantics and cached visual inputs."""

import os
import hashlib
import json
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from openwam.dataloader.robocasa365 import RoboCasa365Dataset
from openwam.model.architectures.utils.common import downsample_video_mask_to_latent


def cache_path(value):
    path = Path(value)
    if "OPENWAM_MOUNT" in os.environ and path.is_relative_to("/mnt"):
        return Path(os.environ["OPENWAM_MOUNT"]) / path.relative_to("/mnt")
    return path


class NativeRows(RoboCasa365Dataset):
    def __init__(self, root, repo, manifest):
        self.rows_root = Path(root) / "rows" / repo
        super().__init__(
            str(cache_path(manifest["data"]) / repo),
            normalization_stats_path=str(Path(root) / "normalization_stats.npy"),
            window_stride=10**9,
            split="train",
            unify_action=True,
            color_jitter=None,
        )
        self.local = {e["episode_index"]: i for (i, e) in enumerate(self._episodes)}

    @lru_cache(maxsize=8)
    def native(self, episode):
        with np.load(self.rows_root / f"episode_{episode:06d}.npz") as x:
            return (x["state"].copy(), x["action"].copy())

    def _read_rows(self, episode_index, start, end):
        (state, action) = self.native(episode_index)
        return (state[start:end].copy(), action[start:end].copy())

    def _read_video(self, episode_index, start, actual_end):
        return [None] * 9


class Human30(torch.utils.data.Dataset):
    def __init__(self, root, split, include_la=True):
        self.include_la = include_la
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.signature = hashlib.sha256(
            json.dumps(self.manifest, sort_keys=True).encode()
        ).hexdigest()
        if not ((self.root / "READY").read_text() == self.signature):
            raise ValueError(
                "legacy_robocasa cache contract failed: (self.root / 'READY').read_text() == self.signature"
            )
        if not (
            hashlib.sha256((self.root / "normalization_stats.npy").read_bytes()).hexdigest()
            == self.manifest["normalization_stats_sha256"]
        ):
            raise ValueError(
                "legacy_robocasa cache contract failed: hashlib.sha256((self.root / 'normalization_stats.npy').read_bytes()).hexdigest() == self.manifest['normalization_stats_sha256']"
            )
        self.rows = [r for r in self.manifest["records"] if r["split"] == split]
        self.cum = np.cumsum([0] + [r["length"] - 1 for r in self.rows])
        self.readers = {}
        self.maps = OrderedDict()

    def __len__(self):
        return int(self.cum[-1])

    def mmap(self, path):
        key = str(path)
        arr = self.maps.pop(key, None)
        if arr is None:
            arr = np.load(path, mmap_mode="r", allow_pickle=False)
        self.maps[key] = arr
        while len(self.maps) > 8:
            self.maps.popitem(last=False)[1]._mmap.close()
        return arr

    @lru_cache(maxsize=128)
    def context(self, prompt):
        p = cache_path(self.manifest["text_cache"]) / (
            hashlib.sha256(prompt.encode()).hexdigest() + ".pt"
        )
        x = torch.load(p, map_location="cpu", weights_only=False)
        if not (x["prompt"] == prompt and x["signature"] == self.manifest["text_signature"]):
            raise ValueError(
                "legacy_robocasa cache contract failed: x['prompt'] == prompt and x['signature'] == self.manifest['text_signature']"
            )
        return x["context"]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        ri = int(np.searchsorted(self.cum, index, side="right") - 1)
        r = self.rows[ri]
        start = int(index - self.cum[ri])
        repo = r["repo"]
        key = Path(repo) / f"episode_{r['episode']:06d}.npy"
        if repo not in self.readers:
            self.readers[repo] = NativeRows(self.root, repo, self.manifest)
        reader = self.readers[repo]
        sample = reader._build_sample(reader.local[r["episode"]], start)
        if not (sample["episode_length"] == r["length"] and sample["prompt"] == r["prompt"]):
            raise ValueError(
                "legacy_robocasa cache contract failed: sample['episode_length'] == r['length'] and sample['prompt'] == r['prompt']"
            )
        v = self.mmap(cache_path(self.manifest["video_cache"]) / key)
        if not (v.shape == (r["length"] - 1, 48, 3, 24, 20) and v.dtype == np.uint16):
            raise ValueError(
                "legacy_robocasa cache contract failed: v.shape == (r['length'] - 1, 48, 3, 24, 20) and v.dtype == np.uint16"
            )
        video = torch.from_numpy(np.array(v[start], copy=True)).view(torch.bfloat16)
        if self.include_la:
            raw = self.mmap(cache_path(self.manifest["la_cache"]) / key)
            if not (raw.shape == (r["length"] - 4, 3, 7, 128) and raw.dtype == np.float32):
                raise ValueError(
                    "legacy_robocasa cache contract failed: raw.shape == (r['length'] - 4, 3, 7, 128) and raw.dtype == np.float32"
                )
            target = torch.zeros(8, 2688)
            valid = torch.zeros(8, 1, dtype=torch.bool)
            for j in range(8):
                t = start + 4 * j
                if t + 4 < r["length"]:
                    target[j] = torch.from_numpy(np.array(raw[t], copy=True).reshape(2688))
                    valid[j] = True
        return dict(
            **({"la_targets": target, "la_valid": valid} if self.include_la else {}),
            input_latents=video,
            actions=sample["action"],
            action_is_pad=~sample["action_mask"],
            proprio=sample["proprio"].reshape(80),
            proprio_mask=sample["proprio_mask"],
            video_is_pad=downsample_video_mask_to_latent(
                ~sample["video_mask"], temporal_factor=4, skip_first=True
            ),
            context=self.context(r["prompt"]),
        )
