"""Inference grids are independent of training timestep coupling."""


def sigma_grid(steps: int, shift: float, device):
    """Return the declared monotone shifted flow grid, including both endpoints."""
    import math

    import torch

    if steps < 1 or not math.isfinite(shift) or shift <= 0:
        raise ValueError("Invalid flow grid")
    grid = torch.linspace(1, 0, steps + 1, device=device)
    return shift * grid / (1 + (shift - 1) * grid)
