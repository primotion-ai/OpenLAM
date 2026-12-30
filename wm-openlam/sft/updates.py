"""Training input preparation and atomic full-state saves."""
import os
import tempfile
from pathlib import Path

import torch


def atomic_save(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        torch.save(data, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def restore(path):
    return torch.load(path, mmap=True, weights_only=True, map_location="cpu")


def trained_heads(commands, optimizer):
    """AdamW creates state only for parameters that have received gradients."""
    return sorted(name for name, head in commands.heads.items()
                  if all("step" in optimizer.state.get(p, {}) for p in head.parameters()))


def joint_inputs(samples, device):
    clean, targets, controls, sources, native, drops, rngs = zip(*samples)
    sigmas, noises = [], []
    for video, rng in zip(clean, rngs, strict=True):
        generator = torch.Generator(device=device).manual_seed(int(rng.integers(2**62)))
        sigmas.append(torch.rand(1, generator=generator, device=device))
        noises.append(torch.randn(video.shape, generator=generator, device=device))
    return (
        torch.cat(clean), torch.cat(targets), controls, sources, native, drops,
        torch.cat(sigmas), torch.cat(noises),
    )


def mask_condition(cfg, native, dropout):
    """Mask only the routed input; train both models against the same auxiliary target."""
    return dropout or (not native and not cfg["latent_condition"])
