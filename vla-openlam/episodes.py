"""YAM / Piper, one synchronized episode per directory. No drivers or network I/O."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from openlam.export import digest
from openlam.label import window

from .init_control import CAMERA_TEACHER_HEADS

CAMERAS = tuple(CAMERA_TEACHER_HEADS)
JOINTS = np.array([True] * 6 + [False] + [True] * 6 + [False])
HORIZON = 50


def relative_actions(state, actions):
    return actions - np.where(JOINTS, state, 0.0)[..., None, :]


def read_stats(path):
    source = json.loads(Path(path).read_text())["norm_stats"]
    quantiles = {}
    for field in ("state", "actions"):
        lo, hi = (np.asarray(source[field][key], np.float32) for key in ("q01", "q99"))
        if (
            lo.shape != (14,)
            or hi.shape != (14,)
            or not np.isfinite([lo, hi]).all()
            or np.any(hi < lo)
        ):
            raise ValueError(f"Invalid {field} train statistics")
        quantiles[field] = (lo, hi - lo + np.float32(1e-6))
    return quantiles


def normalize(x, stats):
    lo, scale = stats
    return (x - lo) / scale * 2 - 1


def decode_actions(pred, state, stats):
    """Invert the quantiles, undo joint deltas and keep gripper coordinates absolute."""
    if pred.shape != (HORIZON, 32) or state.shape != (14,):
        raise ValueError("Expected one predicted 50 x 32 chunk and 14 real state values")
    lo, scale = stats["actions"]
    actions = (pred[:, :14] + 1) / 2 * scale + lo + np.where(JOINTS, state, 0.0)
    if not np.isfinite(actions).all():
        raise ValueError("Invalid predicted actions")
    return actions


def observation(state, images, prompt, stats, tokenizer):
    from openpi_client.image_tools import resize_with_pad

    if (
        state.shape != (14,)
        or not np.isfinite(state).all()
        or set(images) != set(CAMERAS)
        or not prompt.strip()
    ):
        raise ValueError("Provide one raw state, all three named views and an instruction")
    s = normalize(np.asarray(state, np.float32), stats["state"])
    tokens, mask = tokenizer.tokenize(prompt, s)
    rgb = {}
    for c in CAMERAS:
        x = images[c]
        if x.ndim != 3 or x.shape[-1] != 3 or x.dtype != np.uint8:
            raise ValueError(f"Expected uint8 HWC RGB for {c}")
        rgb[c] = resize_with_pad(x, 224, 224).astype(np.float32) / 127.5 - 1
    return dict(
        image=rgb,
        image_mask={c: np.asarray(True) for c in CAMERAS},
        state=np.pad(s, (0, 18)),
        tokenized_prompt=np.asarray(tokens, np.int32),
        tokenized_prompt_mask=np.asarray(mask, bool),
    )


def read_manifest(path):
    path = Path(path)
    doc = json.loads(path.read_text())
    if not isinstance(doc.get("prompt"), str) or not doc["prompt"].strip():
        raise ValueError("One nonempty task instruction is required")
    records = []
    seen = set()
    for row in doc["episodes"]:
        directory = (path.parent / row["path"]).resolve()
        if not directory.is_relative_to(path.parent.resolve()):
            raise ValueError("Keep episodes inside the manifest directory")
        if directory in seen or row["split"] not in {"train", "val", "test"}:
            raise ValueError("Repeated episode or invalid split")
        seen.add(directory)
        if row["split"] != "train":
            continue
        state, actions = (array(directory / (key + ".npy")) for key in ("state", "actions"))
        if (
            state.shape != (len(state), 14)
            or actions.shape != state.shape
            or len(state) < HORIZON
            or not np.isfinite(state).all()
            or not np.isfinite(actions).all()
        ):
            raise ValueError(f"Invalid 14-channel trajectory: {directory.name}")
        for key in CAMERAS:
            images = array(directory / (key + ".npy"))
            if (
                images.dtype != np.uint8
                or images.ndim != 4
                or images.shape[-1] != 3
                or len(images) != len(state)
            ):
                raise ValueError(f"Camera timeline mismatch: {directory.name}/{key}")
        records.append((directory, len(state)))
    if not records:
        raise ValueError("Empty training split")
    return doc["prompt"], records


@lru_cache(maxsize=48)
def array(p):
    return np.load(p, allow_pickle=False, mmap_mode="r")


def source_identity(manifest, records):
    return dict(
        manifest_sha256=digest(manifest),
        episodes=[
            {name: digest(path / (name + ".npy")) for name in ("state", "actions", *CAMERAS)}
            for path, _ in records
        ],
    )


def training_stats(records):
    """Only complete action windows of the train split enter the quantiles."""
    states = []
    actions = []
    for path, n in records:
        s = array(path / "state.npy").astype(np.float32)[: n - HORIZON + 1]
        x = array(path / "actions.npy").astype(np.float32)
        chunks = x[np.arange(len(s))[:, None] + np.arange(HORIZON)]
        actions.append(relative_actions(s, chunks).reshape(-1, 14))
        states.append(s)
    result = {}
    for field, pieces in (("state", states), ("actions", actions)):
        x = np.concatenate(pieces).astype(np.float64)
        result[field] = dict(
            mean=x.mean(0).tolist(),
            std=x.std(0).tolist(),
            q01=np.quantile(x, 0.01, axis=0).tolist(),
            q99=np.quantile(x, 0.99, axis=0).tolist(),
        )
    return {"norm_stats": result}


class Dataset:
    def __init__(self, manifest, stats, tokenizer, label_root=None, *, identity=None):
        self.prompt, self.records = read_manifest(manifest)
        if identity is not None and identity != source_identity(manifest, self.records):
            raise ValueError("Training inputs differ from the prepared data")
        self.ends = np.cumsum([n - HORIZON + 1 for _, n in self.records])
        self.stats = stats
        self.tokenizer = tokenizer
        self.label_root = label_root
        self.teacher = None
        if label_root is not None:
            index = json.loads((label_root / "index.json").read_text())
            if (
                index["manifest_sha256"] != digest(manifest)
                or index["cameras"] != list(CAMERAS)
                or len(index["episodes"]) != len(self.records)
            ):
                raise ValueError("Wrong manifest, camera order, or episode count")
            self.teacher = index["teacher"]
            for i, (path, n) in enumerate(self.records):
                for c in CAMERAS:
                    meta = index["episodes"][i][c]
                    target = label_root / str(i) / (c + ".npy")
                    image_digest = (
                        identity["episodes"][i][c]
                        if identity is not None
                        else digest(path / (c + ".npy"))
                    )
                    if (
                        meta["source"] != image_digest
                        or meta["labels"] != digest(target)
                        or array(target).shape != (n - 1, 7, 1024)
                    ):
                        raise ValueError(f"Stale labels: {path.name} / {c}")

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self, idx):
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)
        i = int(np.searchsorted(self.ends, idx, side="right"))
        t = int(idx - (self.ends[i - 1] if i else 0))
        directory, n = self.records[i]
        state = array(directory / "state.npy")[t].astype(np.float32)
        images = {c: array(directory / (c + ".npy"))[t] for c in CAMERAS}
        obs = observation(state, images, self.prompt, self.stats, self.tokenizer)
        raw = array(directory / "actions.npy")[t : t + HORIZON].astype(np.float32)
        actions = np.pad(
            normalize(relative_actions(state, raw), self.stats["actions"]), ((0, 0), (0, 18))
        )
        targets = {}
        if self.label_root is not None:
            valid = {"action": np.ones(HORIZON, dtype=bool)}
            for c in CAMERAS:
                labels = array(self.label_root / str(i) / (c + ".npy"))
                y, mask = window(labels[:, None], np.ones((n - 1, 1), bool), t, HORIZON)
                targets[c] = {"physical_latent_action": y[:, 0]}
                valid[c] = mask[:, 0]
            targets["valid"] = valid
        return obs, actions, targets


def make_batch(dataset, step, batch=128):
    import jax

    ids = np.random.default_rng(np.random.SeedSequence([42, step])).choice(
        len(dataset), batch, replace=False
    )
    return jax.tree.map(lambda *x: np.stack(x), *(dataset[int(i)] for i in ids))
