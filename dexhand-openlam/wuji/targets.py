"""Per-view alignment. An available input and a supervised transition need not coincide."""

import numpy as np
import torch

from openlam.label import window


def targets(labels, valid, start, *, dex_tail=False):
    values, supervised = window(labels, valid, start, 32)
    available = supervised.copy()
    if dex_tail:
        # FAAS82 keeps the last input through the padded tail, without a loss there.
        if len(valid) == 0 or not (valid == valid[:1]).all():
            raise ValueError("DexJoCo-X needs a fixed, nonempty per-episode camera mask")
        count = min(32, len(labels) - start)
        available[:] = valid[0]
        values[count:] = np.where(valid[-1, :, None, None], labels[-1], 0.0)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite teacher label near transition {start}")
    return torch.from_numpy(values.reshape(32, -1)), torch.from_numpy(
        np.stack((available, supervised), axis=-1)
    )


def wrist_validity(camera_valid, frame_index):
    """A repeated source frame cannot create an extra teacher transition."""
    if camera_valid.shape != frame_index.shape or camera_valid.ndim != 2:
        raise ValueError("Expected availability and source frame indices [time,view]")
    return camera_valid[:-1] & camera_valid[1:] & (frame_index[1:] > frame_index[:-1])
