"""Read-only cache inventory and raw action alignment audit (CPU)."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path

import h5py
import numpy as np
import torch

from clean_teacher import verify_contract
from data_rt import VIEWS, VIDEO_SHAPE, WINDOWS, read_json, _read_eef_actions


def check_array(path, shape, dtype):
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if array.shape != shape or array.dtype != np.dtype(dtype):
        raise ValueError(f"Invalid array: {path}: {array.shape}, {array.dtype}")
    if path.stat().st_size != array.offset + array.nbytes:
        raise ValueError(f"Truncated or extended array: {path}")


def check_all(dataset, cfg):
    """Check every used file's metadata and all raw numeric actions, not TB-scale hashes."""
    for name, expected in read_json(dataset.root / "_SUCCESS.json")["files"].items():
        if hashlib.sha256((dataset.root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Action cache checksum mismatch: {name}")
    label_signature = cfg.la.data_identity.labels
    for rank in range(16):
        verify_contract(read_json(dataset.la_root / f"contract_rank_{rank}.json"), label_signature)
        marker = read_json(dataset.la_root / f"_RANK_{rank}_SUCCESS.json")
        if (marker["rank"], marker["world_size"], marker["records"], marker["contract_sha256"],
                marker["smoke"]) != (rank, 16, 625, label_signature, False):
            raise ValueError(f"Incomplete LA shard {rank}")
    print("PASS: action file SHA-256 and all 16 LA shard contracts", flush=True)
    video_signatures = [read_json(root / "_SUCCESS.json")["contract_sha256"]
                        for root in dataset.video_roots]

    def episode(ep):
        rows = dataset.episodes[ep]
        row = rows[VIEWS[0]]
        length = row["length"]
        video_path, la_paths = dataset.paths[ep]
        for cam, path in zip(VIEWS, la_paths):
            r = rows[cam]
            if any(r[k] != row[k] for k in ("episode_id", "path", "length", "source_stat")):
                raise ValueError(f"Camera misalignment: {row['episode_id']}")
            if (r["camera"], r["gap_frames"], r["fps"], r["temporal_resampling"], r["split"]) != (
                    cam, 1, 15, False, "train"):
                raise ValueError(f"Unexpected plan record: {r}")
            receipt = read_json(dataset.la_root / "receipts" / path.parent.name / (path.stem + ".json"))
            if (receipt["record"] != r or receipt["contract_sha256"] != label_signature
                    or receipt["shape"] != [length - 1, 7, 1024]
                    or receipt["dtype"] != "float32"
                    or receipt["pair_index"] != dict(first=0, last=length-2, gap=1)):
                raise ValueError(f"LA receipt mismatch: {path}")
            check_array(path, (length-1, 7, 1024), np.float32)
        for root, signature in zip(dataset.video_roots, video_signatures):
            check_array(root / video_path, (length-1, *VIDEO_SHAPE), np.uint16)
            receipt = read_json(root / "receipts" / video_path.parent.name / (video_path.stem + ".json"))
            if (receipt["record"] != {k: row[k] for k in ("variant", "episode_id", "length")}
                    or receipt["contract_sha256"] != signature
                    or receipt["shape"] != [length-1, *VIDEO_SHAPE]
                    or receipt["source"] != [[row["path"], row["source_stat"]["size"],
                                              row["source_stat"]["mtime_ns"]]] * 3):
                raise ValueError(f"Video receipt mismatch: {root / video_path}")
        # Mount mapping must not change canonical plan rows, which are cache keys.
        from data_rt import raw_path
        raw = raw_path(row)
        with h5py.File(raw, "r") as f:
            aliases = {}
            for cam in VIEWS:
                if len(f[f"vision/{cam}/colors"]) != length:
                    raise ValueError(f"RGB length mismatch: {raw} {cam}")
            for side in ("left", "right"):
                for suffix, dest in (("ee_poses", "endpose"), ("ee_joint_states", "gripper")):
                    key = f"{side}_{suffix}"
                    state, action = f[f"state/{key}"][:], f[f"action/{key}"][:]
                    if len(state) != length or state.shape != action.shape:
                        raise ValueError(f"Numeric length mismatch: {raw} {key}")
                    np.testing.assert_array_equal(state[1:], action[:-1])
                    aliases[f"endpose/{side}_{dest}"] = np.concatenate((state, action[-1:]))
            eef = _read_eef_actions(aliases).astype(np.float32)
        offset = (dataset.ends[ep-1] if ep else 0) + 2*ep
        if not np.isfinite(eef).all():
            raise ValueError(f"Nonfinite raw EEF: {raw}")
        np.testing.assert_array_equal(dataset.states[offset:offset+length+1], eef)
        prompts = read_json(raw.parent.parent / "instruction" / (raw.stem + ".json"))
        if not prompts.get("seen") or prompts != dataset.instructions[ep]:
            raise ValueError(f"Instruction mismatch: {raw}")

    with ThreadPoolExecutor(max_workers=4) as pool:
        for count, _ in enumerate(pool.map(episode, range(len(dataset.episodes))), 1):
            if count % 250 == 0:
                print(f"PASS: {count}/2500 episodes: raw EEF, prompts, 3 LA and 5 video arrays", flush=True)
    # Cover every task, every augmentation epoch and both normal/tail windows.
    by_task = {}
    for ep, rows in enumerate(dataset.episodes):
        by_task.setdefault(rows[VIEWS[0]]["task"], ep)
    if len(by_task) != 50 or len(dataset) != WINDOWS:
        raise ValueError("Unexpected task/window count")
    for epoch in range(5):
        dataset.set_epoch(epoch)
        for ep in by_task.values():
            start = dataset.ends[ep-1] if ep else 0
            for index in (start, (start+dataset.ends[ep]-1)//2, dataset.ends[ep]-1):
                sample = dataset[index]
                for key in ("input_latents", "actions", "proprio", "la_targets"):
                    if not torch.isfinite(sample[key]).all():
                        raise ValueError(f"Nonfinite {key}: epoch {epoch}, window {index}")
                if sample["la_targets"][~sample["la_valid"].squeeze(-1)].count_nonzero():
                    raise ValueError("Nonzero padded LA")
                if index == dataset.ends[ep]-1:
                    if sample["la_valid"].sum() != 1 or (~sample["action_is_pad"]).sum() != 40:
                        raise ValueError("Incorrect tail masks")
        print(f"PASS: epoch {epoch}: 150 real windows across all 50 tasks", flush=True)
    dataset.set_epoch(0)
    print("PASS: 2500 episodes, 7500 LA arrays, 12500 video arrays, 750 sampled windows. "
          "Large LA/video payloads were not fully hashed; GPU training is a separate check.", flush=True)
