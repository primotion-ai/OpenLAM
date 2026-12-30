"""Recording-level subsets and deterministic exposure schedules for paired RGB."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

SEED = 20261007


@dataclass(frozen=True)
class Recording:
    source: str
    camera: str
    group: str
    seconds: float
    path: Path
    count: int


def read_pool(path: Path) -> list[Recording]:
    """Each shard contains same-camera ordered uint8 RGB pairs from one recording."""
    rows, identities, paths = [], {}, set()
    for row in json.loads(path.read_bytes()):
        key = row["group"]
        identity = row["source"], row["split"]
        if not key or identities.setdefault(key, identity) != identity:
            raise ValueError(f"Cross-source or cross-split recording: {key}")
        if row["split"] != "train":
            continue
        file = (path.parent / row["path"]).resolve()
        if file in paths or not row["camera"]:
            raise ValueError(f"Duplicate shard or missing camera: {file}")
        paths.add(file)
        data = np.load(file, mmap_mode="r", allow_pickle=False)
        if not len(data) or data.dtype != np.uint8 or data.shape[1:] != (2, 224, 224, 3):
            raise ValueError(f"Invalid ordered pairs: {file}")
        duration = float(row["seconds"])
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError(key)
        rows.append(Recording(row["source"], row["camera"], key, duration, file, len(data)))
    return rows


def subset(rows: list[Recording], fraction: int, seed: int = SEED) -> set[str]:
    """Nested duration budgets. Keep at least one group per source/camera."""
    if fraction not in (25, 50, 75, 100):
        raise ValueError("Expected a registered fraction")
    seconds = defaultdict(float)
    groups, cameras = defaultdict(set), defaultdict(set)
    for row in rows:
        seconds[row.group] = max(seconds[row.group], row.seconds)
        groups[row.source].add(row.group)
        cameras[row.source, row.camera].add(row.group)

    def priority(name):
        return hashlib.sha256(f"{seed}|{name}".encode()).digest()

    mandatory = {min(ids, key=priority) for ids in cameras.values()}
    selected = mandatory.copy()
    for ids in groups.values():
        required = sum(seconds[i] for i in sorted(mandatory & ids))
        ranked = sorted(ids - mandatory, key=priority)
        cumulative = np.r_[0.0, np.cumsum([seconds[i] for i in ranked])] + required
        take = int(np.argmin(np.abs(cumulative - cumulative[-1] * fraction / 100)))
        selected.update(ranked[:take])
    return selected


def quotas(weights: dict[str, int], count: int) -> dict[str, int]:
    """Largest-remainder apportionment with explicit integer counts."""
    if count < 1 or not weights or any(type(v) is not int or v < 1 for v in weights.values()):
        raise ValueError("Expected positive integer draw counts")
    total = sum(weights.values())
    output = {k: count * v // total for k, v in weights.items()}
    order = sorted(weights, key=lambda k: (-(count * weights[k] % total), k))
    for k in order[:count - sum(output.values())]:
        output[k] += 1
    return output


def schedule(rows: list[Recording], weights: dict[str, int], count: int,
             fraction: int = 100, seed: int = SEED, prefix=None) -> np.ndarray:
    """Assign source quotas, then preserve each camera position across fractions."""
    if set(weights) != {r.source for r in rows}:
        raise ValueError("Configured and available sources must agree exactly")
    allowed = subset(rows, fraction, seed)
    rng = np.random.default_rng([seed, 0])
    offsets = np.r_[0, np.cumsum([r.count for r in rows])]
    strata = defaultdict(list)
    for i, row in enumerate(rows):
        strata[row.source, row.camera].append(i)
    result = np.empty(count, dtype=np.int64)
    pos = 0
    for source, budget in quotas(weights, count).items():
        if budget == 0:
            continue
        counts = {c: sum(rows[i].count for i in ids)
                  for (s, c), ids in strata.items() if s == source}
        for camera, draws in quotas(counts, budget).items():
            ids = strata[source, camera]
            pool = np.concatenate([np.arange(offsets[i], offsets[i+1]) for i in ids])
            rng.shuffle(pool)
            if fraction < 100:
                keep = np.array([rows[i].group in allowed for i in ids])
                pool = pool[keep[np.searchsorted(offsets[np.array(ids)+1], pool, side="right")]]
            if not len(pool):
                raise ValueError((source, camera))
            result[pos:pos+draws] = np.resize(pool, draws)
            pos += draws
    if pos != count:
        raise RuntimeError("Incomplete schedule")
    if prefix is None:
        rng.shuffle(result)
        return result
    if sum(weights.values()) != count or set(prefix) != set(weights) or any(prefix[k] > weights[k] for k in prefix):
        raise ValueError("Invalid prefix quotas")
    # Split each source across two time windows without duplicating the donor pool.
    first, later = [], []
    start = 0
    for key, amount in weights.items():
        pool = result[start:start + amount]
        rng.shuffle(pool)
        first.append(pool[:prefix[key]])
        later.append(pool[prefix[key]:])
        start += amount
    early, late = np.concatenate(first), np.concatenate(later)
    rng.shuffle(early)
    rng.shuffle(late)
    return np.concatenate([early, late])


def registered_schedule(rows: list[Recording], count: int, fraction: int):
    """Reproduce the published source totals at the 10k and 50k milestones."""
    folder = Path(__file__).parent
    early = json.loads((folder / "10k.json").read_bytes())
    full = json.loads((folder / "50k.json").read_bytes())
    if count == sum(full.values()):
        return schedule(rows, full, count, fraction, prefix=early), [early, full]
    if count > sum(early.values()):
        raise ValueError("Set --mix for a custom run length")
    return schedule(rows, early, count, fraction), early


class PairStream(torch.utils.data.Dataset):
    """Map the global order to rank-local draws without dropping or padding."""
    def __init__(self, rows, order, rank, world, start):
        self.rows = rows
        self.order = order[start + rank::world]
        self.ends = np.cumsum([r.count for r in rows])

    def __len__(self):
        return len(self.order)

    def __getitem__(self, i):
        draw = self.order[i]
        index = int(self.ends.searchsorted(draw, side="right"))
        row = self.rows[index]
        data = np.load(row.path, allow_pickle=False, mmap_mode="r")
        pair = data[draw - self.ends[index] + row.count].copy()
        return torch.from_numpy(pair).permute(0, 3, 1, 2).float() / 255
