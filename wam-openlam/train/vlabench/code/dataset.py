"""Attach teacher transitions to the exact native OpenWAM VLABench window."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch
from openwam.dataloader.vlabench import VLABenchDataset

from contract import CAMERAS, digest, identity, read_json


class LabelCache:
    def __init__(self, root, plan, teacher, verify_payloads=False):
        self.root = Path(root)
        self.rows = [json.loads(line) for line in Path(plan).read_text().splitlines() if line.strip()]
        completed = read_json(self.root / "_SUCCESS.json")
        contracts = list(self.root.glob("contract_rank_*.json"))
        signatures = set()
        plan_id = digest(plan)
        for path in contracts:
            value = read_json(path)
            actual = (value["checkpoint"], value["checkpoint_files_sha256"], value["plan_sha256"],
                      value["gap"], value["tokens"], value["width"], value["representation"],
                      value["max_pairs"], value["max_records_per_rank"])
            expected = (teacher["checkpoint"], teacher["files_sha256"], plan_id, 1, 7, 1024,
                        "posterior_mean", 0, 0)
            if actual != expected:
                raise ValueError(f"Teacher or dataset differs from label contract: {path}")
            signatures.add(identity(value))
        if signatures != {completed["contract_sha256"]} or completed["records"] != len(self.rows):
            raise ValueError("Incomplete or inconsistent label cache")
        self.by_episode = {}
        for row in self.rows:
            key = (int(row["episode_id"]), row["camera"])
            if key in self.by_episode or row["split"] != "train":
                raise ValueError("Expected unique training episode-camera records")
            record_id = identity(row)
            receipt = read_json(self.root / "receipts" / record_id[:2] / (record_id + ".json"))
            tensor = self.root / "posterior_mean" / record_id[:2] / (record_id + ".npy")
            if (receipt["record"] != row or receipt["contract_sha256"] not in signatures
                    or receipt["shape"] != [row["length"] - 1, 7, 1024]):
                raise ValueError(f"Invalid label receipt: {key}")
            if verify_payloads and digest(tensor) != receipt["sha256"]:
                raise ValueError(f"Label checksum differs: {tensor}")
            self.by_episode[key] = (tensor, row["length"])
        self.signature = identity(dict(contract=completed["contract_sha256"], plan=plan_id))

    @lru_cache(maxsize=6)
    def array(self, episode, camera):
        path, length = self.by_episode[(episode, camera)]
        value = np.load(path, mmap_mode="r", allow_pickle=False)
        if value.shape != (length - 1, 7, 1024) or value.dtype != np.float32:
            raise ValueError(f"Wrong label tensor: {path}")
        return value

    def window(self, episode, offset, valid_steps):
        target = np.zeros((32, len(CAMERAS), 7, 1024), dtype=np.float32)
        if not 0 <= valid_steps <= 32 or offset < 0:
            raise ValueError(f"Invalid window: episode={episode} offset={offset} steps={valid_steps}")
        mask = (np.arange(32) < valid_steps)[:, None]
        for view, camera in enumerate(CAMERAS):
            source = f"episode={episode} camera={camera} offset={offset}"
            try:
                values = self.array(episode, camera)
            except (OSError, ValueError, KeyError, EOFError) as exc:
                raise ValueError(f"Invalid teacher payload: {source}") from exc
            count = min(valid_steps, 32, len(values) - offset)
            if count < 0 or count != valid_steps:
                raise ValueError(f"Teacher window exceeds episode: {source}")
            target[:count, view] = values[offset:offset + count]
            if not np.isfinite(target[:count, view]).all():
                raise ValueError(f"Non-finite teacher features: {source}")
        return torch.from_numpy(target.reshape(32, -1)), torch.from_numpy(mask)


class VLABenchWithLA(VLABenchDataset):
    def attach_labels(self, cache):
        self.labels = cache
        for row in self._eps_df.to_dict("records"):
            episode = int(row["episode_index"])
            for camera in CAMERAS:
                if cache.by_episode[(episode, camera)][1] != int(row["length"]):
                    raise ValueError("Teacher and native reader episode lengths disagree")
        return self

    def __getitem__(self, index):
        # Keep data errors associated with the requested physical sample.
        return self._getitem_impl(index)

    def _getitem_impl(self, index):
        sample = super()._getitem_impl(index)
        ep_local = int(np.searchsorted(self._cum_n_starts, index, side="right") - 1)
        offset = int(self._ep_valid_start[ep_local]) + (index - int(self._cum_n_starts[ep_local])) * self._window_stride
        end = int(self._ep_valid_end[ep_local])
        episode = int(self._eps_df.iloc[ep_local]["episode_index"])
        valid_steps = min(32, end - offset - 1)
        target, mask = self.labels.window(episode, offset, valid_steps)
        sample.update(la_targets=target, la_valid=mask)
        return sample
