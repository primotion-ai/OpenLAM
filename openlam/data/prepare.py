"""Convert one timestamped recording and camera to ordered RGB pairs."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def pair_times(seconds, interval=0.4, tolerance=0.05):
    """Nearest observed frame for each target. Never cross a recording boundary."""
    t = np.asarray(seconds, dtype=np.float64)
    if (t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or not np.isfinite([interval, tolerance]).all() or not 0 <= tolerance < interval):
        raise ValueError("Expected increasing finite timestamps and a positive interval")
    target = t + interval
    right = np.minimum(np.searchsorted(t, target), len(t) - 1)
    left = np.maximum(right - 1, 0)
    nearest = np.where(np.abs(t[left] - target) <= np.abs(t[right] - target), left, right)
    valid = np.flatnonzero(np.abs(t[nearest] - target) <= tolerance + 1e-10)
    if not len(valid):
        raise ValueError("No frame pairs satisfy the temporal rule")
    return np.stack((valid, nearest[valid]), axis=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("frames", type=Path, help="One RGB uint8 .npy [T,H,W,3] recording")
    p.add_argument("timestamps", type=Path, help="One .npy vector in seconds")
    p.add_argument("out", type=Path)
    p.add_argument("--interval", type=float, default=0.4)
    p.add_argument("--tolerance", type=float, default=0.05)
    a = p.parse_args()
    frames = np.load(a.frames, mmap_mode="r", allow_pickle=False)
    times = np.load(a.timestamps, allow_pickle=False)
    if (frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8
            or len(frames) != len(times)):
        raise ValueError("Expected aligned uint8 RGB and timestamps")
    pairs = pair_times(times, a.interval, a.tolerance)
    if a.out.exists():
        raise FileExistsError(a.out)
    output = np.lib.format.open_memmap(a.out, mode="w+", dtype="uint8",
                                       shape=(len(pairs), 2, 224, 224, 3))
    for i, pair in enumerate(pairs):
        for j, idx in enumerate(pair):
            output[i, j] = Image.fromarray(frames[idx]).resize((224, 224), Image.Resampling.BICUBIC)
    output.flush()


if __name__ == "__main__":
    main()
