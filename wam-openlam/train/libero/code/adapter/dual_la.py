"""Read native gap-one labels by source episode and camera."""
import json
from pathlib import Path
import numpy as np

VIEWS = ("observation.images.image", "observation.images.wrist_image")


class DualViewLabels:
    def window(self, variant, episode, length, start):
        if not 0 <= start < length:
            raise ValueError(start)
        count = min(32, length - 1 - start)
        targets = np.zeros((32, 2, 7, 1024), np.float32)
        for idx, camera in enumerate(VIEWS):
            raw = np.load(self.paths[variant, episode, camera], mmap_mode="r")
            if raw.shape != (length - 1, 7, 1024) or raw.dtype != np.float32:
                raise ValueError((camera, raw.shape, raw.dtype))
            targets[:count, idx] = raw[start:start+count]
        if not np.isfinite(targets).all():
            raise ValueError("Nonfinite LA target")
        return targets.reshape(32, 14336), (np.arange(32) < count)[:, None]


