"""Fit native teacher-space statistics on valid training transitions."""

import hashlib
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

import numpy as np

from wam_openlam.latent_action.layout import ViewLayout
from wam_openlam.latent_action.objective import LatentObjective

SCHEMA = "train_moments_v1"


def checksum(stats):
    payload = json.dumps(stats, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _episode_moments(read, row, dims):
    labels, cameras = read(row)
    valid = np.asarray(cameras)
    if valid.shape == (dims[0],):
        # Preserve the original per-episode 0/1 mask contract.
        valid = np.broadcast_to(valid.astype(bool), (len(labels), dims[0]))
    if labels.shape[1:] != dims or valid.shape != labels.shape[:2] or valid.dtype != np.bool_:
        raise ValueError("Label cache does not match configured view layout")
    partials = []
    for i in range(dims[0]):
        for start in range(0, len(labels), 64):
            use = valid[start : start + 64, i]
            if not use.any():
                continue
            block = labels[start : start + 64, i][use].astype(np.float64)
            if not np.isfinite(block).all():
                raise ValueError(f"Non-finite LA values in {row['tensor']}")
            partials.append((i, block.sum(axis=0), np.square(block).sum(axis=0)))
    return valid.sum(0, dtype=np.int64), partials


def _ordered_moments(read, rows, dims, workers):
    if workers == 1:
        for row in rows:
            yield _episode_moments(read, row, dims)
        return
    # Keep at most one episode per worker in flight, including completed results.
    rows = iter(rows)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque(
            pool.submit(_episode_moments, read, row, dims)
            for row in islice(rows, workers)
        )
        while pending:
            yield pending.popleft().result()
            row = next(rows, None)
            if row is not None:
                pending.append(pool.submit(_episode_moments, read, row, dims))


def fit(cache, rows, layout=ViewLayout(), workers=1):
    if workers < 1:
        raise ValueError("Expected positive LA stats worker count")
    rows = list(rows)
    if any(row["split"] != "train" for row in rows) or len(
        {r["tensor"] for r in rows}
    ) != len(rows):
        raise ValueError("LA statistics require unique training episodes")
    dims = (layout.count, 7, 1024)
    sums, squares = np.zeros(dims), np.zeros(dims)
    transitions = np.zeros(layout.count, dtype=np.int64)
    read = getattr(cache, "read_for_stats", cache.episode)
    for counts, partials in _ordered_moments(read, rows, dims, workers):
        transitions += counts
        # Preserve the historical addition order, including the 64-transition blocks.
        for i, block_sum, block_square in partials:
            sums[i] += block_sum
            squares[i] += block_square
    if min(transitions) == 0:
        raise ValueError("Need real transitions from each of the configured cameras")
    counts = transitions * 7 * 1024
    means = sums.sum(axis=(1, 2)) / counts
    second = squares.sum(axis=(1, 2)) / counts
    deviations = np.sqrt(np.maximum(second - means**2, 0))
    pooled_mean = sums.sum() / counts.sum()
    pooled_std = float(np.sqrt(max(0, squares.sum() / counts.sum() - pooled_mean**2)))
    if min(deviations) <= 0:
        raise ValueError("Cannot standardize constant teacher features")
    per_camera = (
        max(deviations) / min(deviations) > 1.25 or np.ptp(means) > 0.25 * pooled_std
    )
    n = transitions[:, None, None]
    variance = np.maximum(squares / n - (sums / n) ** 2, 0)
    return dict(
        schema=SCHEMA,
        label_manifest_sha256=cache.signature,
        cameras=list(layout.cameras),
        episodes=len(rows),
        transitions=transitions.tolist(),
        camera_mean=means.tolist(),
        camera_std=deviations.tolist(),
        near_constant_dims=(variance < (deviations[:, None, None] * 1e-3) ** 2)
        .sum(axis=(1, 2))
        .tolist(),
        mode="per_camera" if per_camera else "global",
        mean=means.tolist() if per_camera else [float(pooled_mean)] * layout.count,
        std=deviations.tolist() if per_camera else [pooled_std] * layout.count,
    )


def validate(record, signature, layout=ViewLayout()):
    data = dict(record)
    sha = data.pop("sha256", None)
    if (
        sha != checksum(data)
        or data["schema"] != SCHEMA
        or data["cameras"] != list(layout.cameras)
        or data["label_manifest_sha256"] != signature
    ):
        raise ValueError(
            "LA statistics do not match their checksum, camera order or label manifest"
        )
    LatentObjective("x0", data["mean"], data["std"])
    if len(data["mean"]) != layout.count:
        raise ValueError("Wrong number of LA statistics")
    return data
