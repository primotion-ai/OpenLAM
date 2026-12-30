"""Historical QPeak draw positions for the 50k full-pool run.

The order only applies to the original ordering of the eligible frame pairs.
No sample identities or storage locations are included.
"""
from bisect import bisect_right
import hashlib

import numpy as np

BATCH = 1440
START = 35_000 * BATCH
STOP = 50_000 * BATCH
SOURCE_COUNT = 72_731_541
SOURCE_ORDER = "a886fb509adf10467ffe463e45f1dc2673aa202eb628f8aab07aa1863682a0d9"
RISK_STEPS = (36325, 36756, 37226, 37576, 37868)
CONFIRMED_AND_STATIC = (350, 647, 846, 877, 900, 1193, 1219, 1245, 1254, 1292)
RANGES = tuple([((35408 - 1) * BATCH + i, 1) for i in CONFIRMED_AND_STATIC]
               + [((s - 1) * BATCH, BATCH) for s in RISK_STEPS])
STARTS = tuple(a for a, _ in RANGES)
DONORS = tuple(STOP + sum(n for _, n in RANGES[:i]) for i in range(len(RANGES)))


def original_draw(draw: int, epoch: int) -> int:
    """Resolve a training slot against the original frozen permutation."""
    if epoch != 0 or not 0 <= draw < STOP:
        raise ValueError("This continuation schedule ends at 50K of epoch zero")
    i = bisect_right(STARTS, draw) - 1
    if i >= 0 and draw < STARTS[i] + RANGES[i][1]:
        return DONORS[i] + draw - STARTS[i]
    return draw



def first_epoch() -> np.ndarray:
    """Recreate the full original 50k permutation in memory without loading any videos."""
    order = np.arange(SOURCE_COUNT, dtype="<i4")
    np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261007, 0]))).shuffle(order)
    if hashlib.sha256(memoryview(order)).hexdigest() != SOURCE_ORDER:
        raise RuntimeError("Incompatible permutation")
    selected = order[:STOP].copy()
    for (start, count), donor in zip(RANGES, DONORS, strict=True):
        selected[start:start+count] = order[donor:donor+count]
    return selected
