"""RoboTwin clean cached SFT samples, with independent RGB, LA and action tail masks."""
import argparse
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
import fcntl
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch
from openwam.dataloader.robotwin import _resolve_prompt
from openwam.dataloader.transforms.normalize import Normalizer, YAML_TO_NORM_MODE, load_mode_stats
from openwam.dataloader.utils.unify_action import UNIFY_DIM, map_to_unify, parse_unify_spec
from openwam.dataloader.utils.stats_computation.robotwin_stats_computation import (
    _ModeAccumulator, _pin_eef_rot6d_identity, _read_eef_actions,
)
from openwam.model.architectures.utils.common import downsample_video_mask_to_latent

VIEWS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
ALL_VIEWS = (*VIEWS, "cam_third_view")
VIDEO_SHAPE = (48, 3, 24, 20)
WINDOWS = 546393


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


@lru_cache(maxsize=1)
def plan_signature():
    return hashlib.sha256(Path(os.environ["ROBOTWIN_PLAN"]).read_bytes()).hexdigest()


def plan_rows():
    plan = Path(os.environ["ROBOTWIN_PLAN"]).read_bytes()
    groups = {}
    for line in plan.splitlines():
        row = json.loads(line)
        groups.setdefault(row["episode_id"], {})[row["camera"]] = row
    return [groups[name] for name in sorted(groups)]


def numeric_root():
    return Path(os.environ.get("ROBOTWIN_ACTION_CACHE", Path(__file__).resolve().parent / "action_cache"))


def raw_path(row):
    # Preserve the plan row verbatim for cache keys. Only relocate the physical read.
    suffix = Path(row["task"]) / "aloha_agilex/data" / Path(row["path"]).name
    if len(suffix.parts) != 4 or suffix.is_absolute() or tuple(Path(row["path"]).parts[-4:]) != suffix.parts or ".." in suffix.parts:
        raise ValueError(f"Unexpected episode path for {row['episode_id']}")
    path = Path(os.environ["ROBOTWIN_RAW_ROOT"]) / suffix
    if path.stat().st_size != row["source_stat"]["size"]:
        raise ValueError(f"Episode size differs from the label plan: {path}")
    return path


def read_trajectory(rows):
    row = rows[VIEWS[0]]
    path = raw_path(row)
    length = row["length"]
    # Official pkl2hdf5 stores state[:-1], action[1:], vision[:-1].
    # Restore the last numeric state from the last action, including at episode tails.
    with h5py.File(path, "r") as f:
        aliases = {}
        for side in ("left", "right"):
            for suffix, dest in (("ee_poses", "endpose"), ("ee_joint_states", "gripper")):
                key = f"{side}_{suffix}"
                state = f[f"state/{key}"][:]
                action = f[f"action/{key}"][:]
                if (len(state) != length or state.shape != action.shape or
                        not np.array_equal(action[:-1], state[1:])):
                    raise ValueError(f"Unaligned state/action: {path} {key}")
                aliases[f"endpose/{side}_{dest}"] = np.concatenate((state, action[-1:]))
        # Reuse exactly the OpenWAM reader's float64 quaternion-to-6D conversion
        # and gripper layout used by the official statistics implementation.
        eef = _read_eef_actions(aliases)
    if eef.shape != (length + 1, 20) or not np.isfinite(eef).all():
        raise ValueError(f"Invalid EEF states: {path}")
    instructions = read_json(path.parent.parent / "instruction" / (path.stem + ".json"))
    if not instructions.get("seen"):
        raise ValueError(f"Missing training instructions: {path}")
    return eef, instructions


def prepare():
    root = numeric_root()
    root.mkdir(parents=True, exist_ok=True)
    dest = root / plan_signature()
    with (root / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (dest / "_SUCCESS.json").is_file():
            print(f"Using RoboTwin actions and statistics at {dest}", flush=True)
            return
        episodes = plan_rows()
        accum = _ModeAccumulator(20)
        prompt_table = []
        with TemporaryDirectory(dir=root, prefix=".building-") as tmp:
            work = Path(tmp)
            states = np.lib.format.open_memmap(work / "eef.npy", mode="w+", dtype=np.float32,
                                               shape=(WINDOWS + 2*len(episodes), 20))
            offset = 0
            from loader_resources import prep_workers
            with ThreadPoolExecutor(max_workers=prep_workers()) as pool:
                for i, (eef, prompts) in enumerate(pool.map(read_trajectory, episodes), 1):
                    accum.update(eef)
                    states[offset:offset+len(eef)] = eef
                    offset += len(eef)
                    prompt_table.append(prompts)
                    if i % 250 == 0:
                        print(f"[RoboTwin actions] {i}/{len(episodes)} episodes", flush=True)
            if offset != len(states):
                raise ValueError("Numeric cache length and plan disagree")
            states.flush()
            del states
            np.save(work / "normalization_stats.npy", dict(eef=_pin_eef_rot6d_identity(accum.finalize()),
                                                          num_timesteps=offset))
            (work / "instructions.json").write_text(json.dumps(prompt_table, ensure_ascii=False))
            sums = {name: hashlib.sha256((work/name).read_bytes()).hexdigest()
                    for name in ("eef.npy", "normalization_stats.npy", "instructions.json")}
            (work / "_SUCCESS.json").write_text(json.dumps(dict(plan=plan_signature(), windows=WINDOWS, files=sums)))
            work.chmod(0o755)
            work.rename(dest)


@lru_cache(maxsize=64)
def read_array(path, expected_shape, dtype):
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if array.shape != expected_shape or array.dtype != dtype:
        raise ValueError(f"Unexpected cache tensor at {path}: {array.shape} {array.dtype}")
    return array


class RoboTwinDataset(torch.utils.data.Dataset):
    def __init__(self, cfg):
        self.episodes = plan_rows()
        self.la_root = Path(os.environ["ROBOTWIN_LA_CACHE"])
        self.root = numeric_root() / plan_signature()
        marker = read_json(self.root / "_SUCCESS.json")
        self.epoch_index = torch.zeros((), dtype=torch.int64).share_memory_()
        self.video_roots = [Path(os.environ["ROBOTWIN_JITTER_ROOT"]) / f"epoch_{i}" / "robotwin_clean/video"
                            for i in range(cfg.training.num_epochs)]
        video_signatures = [read_json(root / "_SUCCESS.json")["contract_sha256"] for root in self.video_roots]
        la = read_json(self.la_root / "_SUCCESS.json")
        self.signature = digest(dict(actions=marker, video=video_signatures, la=la["contract_sha256"],
                                     la_views=VIEWS))
        self.normalization_stats_path = str(self.root / "normalization_stats.npy")
        self.normalization_stats = load_mode_stats(self.normalization_stats_path, "eef")
        self.normalizer = Normalizer(mode=YAML_TO_NORM_MODE["min-max"], stats=self.normalization_stats)
        self.dst = parse_unify_spec(cfg.dataloader.unify_action_map, UNIFY_DIM)
        self.states = read_array(self.root / "eef.npy", (WINDOWS + 5000, 20), np.float32)
        self.instructions = read_json(self.root / "instructions.json")
        self.ends = []
        self.paths = []
        count = 0
        for rows in self.episodes:
            row = rows[VIEWS[0]]
            count += row["length"] - 1
            self.ends.append(count)
            key = digest({name: row[name] for name in ("variant", "episode_id", "length")})
            vid_path = Path("windows") / key[:2] / (key + ".npy")
            cams = []
            for cam in VIEWS:
                key = digest(rows[cam])
                cams.append(self.la_root / "posterior_mean" / key[:2] / (key + ".npy"))
            self.paths.append((vid_path, cams))
        if count != WINDOWS or len(self.instructions) != len(self.episodes):
            raise ValueError("Action cache does not match the plan")

    def set_epoch(self, epoch):
        self.epoch_index.fill_(epoch)

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, i):
        if not 0 <= i < len(self):
            raise IndexError(i)
        ep = bisect_right(self.ends, i)
        window_offset = self.ends[ep-1] if ep else 0
        start = i - window_offset
        row = self.episodes[ep][VIEWS[0]]
        length = row["length"]
        # Each episode has T-1 visual transitions and T+1 numeric states.
        state_offset = window_offset + 2*ep
        state_idx = state_offset + np.minimum(start + np.arange(33), length)
        norm = self.normalizer.normalize(self.states[state_idx]).astype(np.float32)
        values, dims = map_to_unify(norm, self.dst, UNIFY_DIM)
        available_actions = min(32, length-start)
        available_la = min(32, length-1-start)
        vpath, cams = self.paths[ep]
        video = read_array(self.video_roots[self.epoch_index.item()] / vpath, (length-1, *VIDEO_SHAPE), np.uint16)
        targets = np.zeros((32, 3, 7, 1024), dtype=np.float32)
        for j, path in enumerate(cams):
            la = read_array(path, (length-1, 7, 1024), np.float32)
            targets[:available_la, j] = la[start:start+available_la]
        # The packed official videos omit the terminal image. Preserve masks for
        # actual RGB/LA availability separately from the final numeric action.
        frames_pad = torch.arange(0,33,4) + start >= length
        filename = Path(row["path"]).name
        instructions = {Path(filename).stem + ".json": self.instructions[ep]}
        prompt = _resolve_prompt(instructions, filename, "train", row["task"].replace("_", " "))
        valid_actions = (np.arange(32) < available_actions)[:,None] & dims[None,:]
        return dict(input_latents=torch.from_numpy(video[start].copy()).view(torch.bfloat16),
                    prompt=prompt, actions=torch.from_numpy(values[1:]), action_is_pad=torch.from_numpy(~valid_actions),
                    proprio=torch.from_numpy(values[0]), proprio_mask=torch.from_numpy(dims[None,:]),
                    video_is_pad=downsample_video_mask_to_latent(frames_pad, temporal_factor=4, skip_first=True),
                    la_targets=torch.from_numpy(targets.reshape(32, -1)),
                    la_valid=(torch.arange(32) < available_la)[:,None])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", required=True, action="store_true")
    parser.parse_args()
    prepare()
