"""Clip-consistent OpenWAM PIL colour jitter with reproducible per-window factors."""
import random

RANGES = (0.2, 0.2, 0.2)


def contract(epoch):
    return dict(seed=42, epoch=epoch, brightness=RANGES[0], contrast=RANGES[1], saturation=RANGES[2],
                hue=0., algorithm="openwam_pil_per_window_v1")


def augment(item, epoch):
    import numpy as np
    from PIL import Image, ImageEnhance
    episode, start, images = item
    rng = random.Random(f"42/{epoch}/{episode}/{start}")
    b, c, s = (1 + rng.uniform(-v, v) for v in RANGES)
    result = []
    for image in images:
        frame = ImageEnhance.Brightness(Image.fromarray(image)).enhance(b)
        frame = ImageEnhance.Contrast(frame).enhance(c)
        result.append(np.asarray(ImageEnhance.Color(frame).enhance(s)))
    return episode, start, result
