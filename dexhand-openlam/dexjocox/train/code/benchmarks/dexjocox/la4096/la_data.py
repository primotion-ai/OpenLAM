"""Read native OpenLAM posterior means produced by the sibling labeling script."""
import hashlib
import json
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np

from openwam.model.latent_action.layout import DEFAULT_CAMERAS as CAMERAS, ViewLayout


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def window(tokens, cameras, start, length):
    if not 0 <= start < length:
        raise IndexError(start)
    count = min(32, length - 1 - start)
    if tokens.shape != (length - 1, len(cameras), 7, 1024):
        raise ValueError("LA episode shape disagrees with the ordered camera mask")
    targets = np.zeros((32, len(cameras), 7, 1024), dtype=np.float32)
    valid = np.zeros((32, len(cameras)), dtype=bool)
    targets[:count] = tokens[start:start + count]
    valid[:count] = cameras
    if count < 32 and length > 1:
        targets[count:] = tokens[length - 2]
    available = np.broadcast_to(np.asarray(cameras, dtype=bool), valid.shape)
    targets[~available] = 0
    # Keep the original packed-collate two-field interface. Last axis separates
    # what the policy can observe from where a real teacher target exists.
    return targets.reshape(32, -1), np.stack((available, valid), axis=-1)


class LabelCache:
    def __init__(self, path, reader, layout=ViewLayout(), *, allow_receipts=False):
        self.path = Path(path)
        manifest = self.path / "manifest.json"
        self.signature = digest(manifest)
        data = json.loads(manifest.read_text())
        count = len(reader.rows)
        if not count or len({row["tensor"] for row in reader.rows}) != count:
            raise ValueError("Expected a nonempty list of unique episode tensors")
        complete = self.path / "COMPLETE.json"
        if complete.exists():
            done = json.loads(complete.read_text())
            if done != dict(passed=True, manifest_sha256=self.signature, episodes=count):
                raise ValueError("Invalid COMPLETE.json")
        elif allow_receipts:
            # Each receipt is atomically published after rename and hashing of its array.
            required = {hashlib.sha256(row["tensor"].encode()).hexdigest()[:24] for row in reader.rows}
            receipts = {p.stem for p in (self.path / "episodes").glob("*.json")}
            if len(required) != count or required != receipts:
                raise ValueError(f"LA receipts pending or mismatched: {len(required & receipts)}/{count}")
        else:
            raise ValueError(f"Full verified label set required: {complete}")
        provenance = data.get("teacher", {})
        if (not provenance.get("tier") or type(provenance.get("step")) is not int
                or provenance["step"] < 0):
            raise ValueError("Missing label teacher tier or training step")
        self.teacher = provenance
        expected = dict(
                        cameras=list(CAMERAS), shape=[3, 7, 1024], hz=20, gap=1,
                        episodes=count, dtype="float32", encoder_weights="bfloat16",
                        representation="posterior_mean", dataset_sha256=digest(reader.root / "episodes.json"))
        if any(data.get(k) != v for k, v in expected.items()):
            raise ValueError("Dataset or label format does not match the training inputs")
        self.cache = OrderedDict()
        self.select_layout(layout)

    def select_layout(self, layout):
        indices = layout.indices_in(CAMERAS)
        self.cache.clear()
        self.layout = layout
        self.indices = indices

    def _open_episode(self, row, *, check_storage=False):
        tensor = row["tensor"]
        key = hashlib.sha256(tensor.encode()).hexdigest()[:24]
        path = self.path / "episodes" / (key + ".npy")
        info = json.loads(path.with_suffix(".json").read_text())
        cameras = [c in row["videos"] for c in CAMERAS]
        if (info["tensor"], info["manifest"], info["cameras"]) != (tensor, self.signature, cameras):
            raise ValueError(f"Episode identity or camera mismatch: {tensor}")
        arr = np.load(path, mmap_mode="r")
        if arr.shape != (row["steps"] - 1, 3, 7, 1024) or arr.dtype != np.float32:
            raise ValueError(f"Unexpected native teacher labels: {path}")
        if check_storage and (not re.fullmatch("[0-9a-f]{64}", info.get("sha256", ""))
                              or arr.offset + arr.nbytes != path.stat().st_size):
            raise ValueError(f"Invalid label receipt or array length: {path}")
        if self.layout.cameras != CAMERAS:
            # Slice per camera at window time; keep full mmap out of resident memory.
            cameras = [cameras[i] for i in self.indices]
        return arr, cameras

    def _source(self, row):
        tensor = row["tensor"]
        if tensor not in self.cache:
            arr, cameras = self._open_episode(row)
            self.cache[tensor] = arr, cameras
            if len(self.cache) > 8:
                self.cache.popitem(last=False)
        self.cache.move_to_end(tensor)
        return self.cache[tensor]

    def _select(self, arr):
        if self.layout.cameras == CAMERAS:
            return arr
        return np.take(arr, self.indices, axis=1)

    def read_for_stats(self, row):
        # Each parallel scan owns its mmap. The training worker's LRU is untouched.
        arr, cameras = self._open_episode(row, check_storage=True)
        return self._select(arr), cameras

    def episode(self, row):
        arr, cameras = self._source(row)
        return self._select(arr), cameras

    def get(self, row, start):
        arr, cameras = self._source(row)
        length = row["steps"]
        if not 0 <= start < length:
            raise IndexError(start)
        begin = min(start, max(0, length - 2))
        chunk = self._select(arr[begin:begin + 32])
        return window(chunk, cameras, start - begin, len(chunk) + 1)
