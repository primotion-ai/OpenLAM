import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .media import WIDTHS


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Plan:
    def __init__(self, catalog, cfg):
        self.cfg = cfg
        self.rows = defaultdict(list)
        for line in Path(catalog).open():
            row = json.loads(line)
            if (
                row["split"] == "train"
                and row.get("length", cfg["frames"]) >= cfg["frames"]
            ):
                self.rows[row["source"]].append(row)
        if any(not self.rows[k] or w <= 0 for k, w in cfg["mix"].items()):
            raise ValueError("Each configured source needs records and positive weight")

    def draw(self, step, slot, align=False):
        rng = np.random.default_rng([self.cfg["seed"], int(align), step, slot])
        names = sorted(self.cfg["mix"])
        if align:
            names = [k for k in names if k in WIDTHS]
        weights = np.asarray([self.cfg["mix"][k] for k in names], dtype=float)
        src = str(rng.choice(names, p=weights / weights.sum()))
        rows = self.rows[src]
        return rows[rng.integers(len(rows))], rng
