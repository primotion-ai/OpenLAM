"""Native EEF58 <-> OpenWAM80 using checkpoint-bound training-only statistics."""

import json
from pathlib import Path

import numpy as np

SLOTS = [*range(9), *range(10, 30), *range(34, 43), *range(44, 64)]


def normalize(raw: np.ndarray, stats: dict[str, np.ndarray], kind: str) -> np.ndarray:
    """Scatter measured state or absolute action and preserve all 40 finger coordinates."""
    raw = np.asarray(raw, dtype=np.float32)
    if raw.shape[-1] != 58 or not np.isfinite(raw).all():
        raise ValueError("Expected finite EEF58")
    out = np.zeros(raw.shape[:-1] + (80,), np.float32)
    out[..., SLOTS] = np.clip(
        2
        * (raw - stats[kind + "_min"])
        / np.maximum(stats[kind + "_max"] - stats[kind + "_min"], 1e-6)
        - 1,
        -1,
        1,
    )
    return out


def decode(actions: np.ndarray, stats: dict[str, np.ndarray]) -> np.ndarray:
    """Gather absolute SDK-flange EEF58, with hands in radians."""
    actions = np.asarray(actions, dtype=np.float32)
    if actions.shape[-1] != 80 or not np.isfinite(actions).all():
        raise ValueError("Expected finite 80-D action")
    lo, hi = stats["action_min"], stats["action_max"]
    return ((actions[..., SLOTS] + 1) / 2 * np.maximum(hi - lo, 1e-6) + lo).astype(np.float32)


def read_stats(path):
    """Read only numeric EEF58 JSON exported with a policy."""
    values = json.loads(Path(path).read_text())
    expected = {field + suffix for field in ("action", "state") for suffix in ("_min", "_max")}
    if set(values) != expected:
        raise ValueError("Expected state and action min/max arrays")
    arrays = {k: np.asarray(x, dtype=np.float32) for k, x in values.items()}
    if any(x.shape != (58,) or not np.isfinite(x).all() for x in arrays.values()):
        raise ValueError("Invalid EEF58 statistics")
    for key in ("state", "action"):
        if np.any(arrays[key + "_min"] > arrays[key + "_max"]):
            raise ValueError("Inverted statistics")
    return arrays
