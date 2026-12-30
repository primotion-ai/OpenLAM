"""Current-observation and no-vision views of the same full-window dataset."""

from functools import lru_cache

import torch

from .legacy_la import LiberoLAWindows, pack_window
from .legacy_video import KEYS, video_path


class ObservedWindows(LiberoLAWindows):
    def __init__(self, root, with_observation=True):
        super().__init__(root)
        self.with_observation = with_observation

    @lru_cache(maxsize=8)
    def shard(self, i):
        r = self.rows[i]
        x = torch.load(video_path(self.root, r), map_location="cpu", weights_only=False, mmap=True)
        if x["signature"] != self.signature or x["record"] != r:
            raise ValueError("Stale source shard")
        return {
            **{k: x[k] for k in KEYS},
            **({"obs_latents": x["input_latents"][:, :, :1]} if self.with_observation else {}),
        }

    def __getitem__(self, index):
        ri, wi = map(int, self.index[index])
        row = self.rows[ri]
        shard = self.shard(ri)
        target, valid = pack_window(self.la_episode(row["root"], row["episode"]), row["starts"][wi])
        sample = {
            **{k: shard[k][wi] for k in KEYS},
            "context": self.text(row["prompt"]),
            "la_targets": target,
            "la_valid": valid,
        }
        if self.with_observation:
            sample["obs_latents"] = shard["obs_latents"][wi].clone()
        return sample
