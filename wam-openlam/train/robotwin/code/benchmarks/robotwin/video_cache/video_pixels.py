"""Build the reference Pillow color transforms as byte tables and apply them on device."""

import random

import numpy as np
import torch
from PIL import Image

from jitter import RANGES


_LEVELS = np.arange(256, dtype=np.uint8)
_RAMP = Image.fromarray(_LEVELS.reshape(1, 256))
_BLACK = Image.new("L", _RAMP.size)
_SOURCE = Image.fromarray(np.tile(_LEVELS, (256, 1)))
_BASE = Image.fromarray(np.tile(_LEVELS[:, None], (1, 256)))


def _tables(key, start, epoch):
    rng = random.Random(f"42/{epoch}/{key}/{start}")
    brightness, contrast, saturation = (1 + rng.uniform(-v, v) for v in RANGES)
    return (
        np.asarray(Image.blend(_BLACK, _RAMP, brightness)).reshape(256),
        np.asarray(Image.blend(_BASE, _SOURCE, contrast)),
        np.asarray(Image.blend(_BASE, _SOURCE, saturation)),
    )


def _luma(rgb):
    # Pillow's RGB -> L conversion uses 16-bit fixed-point coefficients.
    r, g, b = rgb.to(torch.int32).unbind(-1)
    return (19595 * r + 38470 * g + 7471 * b + 32768) >> 16


def augment_tile(items, epoch, device):
    """Return uint8 [batch, frames, height, width, RGB], as in jitter.augment."""
    tables = [_tables(key, start, epoch) for key, start, _ in items]
    bright, contrast, color = [
        torch.from_numpy(np.stack(group)).to(device).reshape(-1)
        for group in zip(*tables)
    ]
    raw = torch.from_numpy(np.asarray([frames for _, _, frames in items])).to(device)
    lane = torch.arange(len(items), device=device, dtype=torch.int64).view(-1, 1, 1, 1, 1)
    rgb = bright[lane * 256 + raw]
    count = rgb.shape[2] * rgb.shape[3]
    sums = _luma(rgb).sum(dim=(2, 3), keepdim=True)
    mean = ((2 * sums + count) // (2 * count)).unsqueeze(-1)
    offset = lane * 65536
    rgb = contrast[offset + mean * 256 + rgb]
    return color[offset + _luma(rgb).unsqueeze(-1) * 256 + rgb]


def vae_input(items, epoch, device):
    """Use bounded tiles for augmentation and retain one large BF16 VAE forward."""
    height, width, _ = items[0][2][0].shape
    pixels = torch.empty((len(items), 3, len(items[0][2]), height, width),
                         dtype=torch.bfloat16, device=device)
    for start in range(0, len(items), 8):
        tile = augment_tile(items[start:start + 8], epoch, device)
        pixels[start:start + len(tile)].copy_(tile.permute(0, 4, 1, 2, 3))
    return pixels.mul_(2 / 255).sub_(1)
