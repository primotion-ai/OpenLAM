"""Align frozen teacher outputs to policy episode/frame/camera identities."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np

from lam_scaling.artifacts import read_json
from lam_scaling.extraction.cache import verify_cache


class LatentFeatureStore:
    """Indexed cache reader; future offsets clamp to genuine cached terminal self-pairs."""

    def __init__(
        self,
        root: Path,
        expected_sha256: str,
        lengths: dict[int, int],
        *,
        episode_uid_prefix: str = "",
        interval_frames: int = 1,
        cameras: tuple[str, ...] = ("base_0_rgb", "left_wrist_0_rgb"),
        max_open: int = 2,
    ):
        self.root = root
        self._contract = verify_cache(root, expected_contract_sha256=expected_sha256)
        if self._contract["representation"] != "raw_pre_vq":
            raise ValueError("Pi05 joint flow expects continuous raw pre-VQ teacher targets")
        teacher = self._contract["teacher"]
        if (teacher["action_tokens"], teacher["latent_dim"]) != (7, 128):
            raise ValueError("Pi05 joint projection requires 7x128 latents")
        self.lengths, self.prefix, self.cameras = lengths, episode_uid_prefix, cameras
        self.max_open = max_open
        self._arrays = OrderedDict()
        self.index = {}
        for part in read_json(root / "_SUCCESS")["parts"]:
            receipt = read_json(root / part["path"])
            for ordinal, row in enumerate(receipt["rows"]):
                key = (row["physical_episode_uid"], row["camera"], row["frame_indices"][0])
                if key in self.index:
                    raise ValueError("Ambiguous episode/camera/frame in teacher cache")
                self.index[key] = (receipt["values"], ordinal, row["frame_indices"][1])
        expected = set()
        for episode, length in lengths.items():
            for frame in range(length):
                for camera in cameras:
                    key = (f"{episode_uid_prefix}{episode}", camera, frame)
                    expected.add(key)
                    if key not in self.index or self.index[key][2] != min(
                        frame + interval_frames, length - 1
                    ):
                        raise ValueError(f"Missing or temporally misaligned teacher pair: {key}")
        if set(self.index) != expected:
            raise ValueError("Teacher cache contains extra/unbound policy identities")

    def _read(self, filename: str, row: int):
        if filename not in self._arrays:
            self._arrays[filename] = np.load(
                self.root / filename, mmap_mode="r", allow_pickle=False
            )
        self._arrays.move_to_end(filename)
        while len(self._arrays) > self.max_open:
            _, array = self._arrays.popitem(last=False)
            array._mmap.close()
        return self._arrays[filename][row]

    def window(self, episode: int, frame: int, horizon: int) -> np.ndarray:
        """Order is [future offset, camera, token, latent]; never feed future images to prefix."""
        length = self.lengths[episode]
        if not 0 <= frame < length or horizon < 1:
            raise ValueError("Invalid policy episode/frame/horizon")
        output = np.empty((horizon, len(self.cameras), 7, 128), np.float32)
        for offset in range(horizon):
            current = min(frame + offset, length - 1)
            for view, camera in enumerate(self.cameras):
                filename, row, _ = self.index[(f"{self.prefix}{episode}", camera, current)]
                output[offset, view] = self._read(filename, row)
        return output

    def contract(self):
        return self._contract

    def close(self):
        for array in self._arrays.values():
            array._mmap.close()
        self._arrays.clear()
