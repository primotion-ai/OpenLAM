"""Shared diagonal-Gaussian numerics; sampling and KL use the same posterior."""

import torch
from torch import Tensor


def bound_posterior(mean: Tensor, logvar: Tensor, limit: float | None) -> tuple[Tensor, Tensor]:
    """Apply the recovered V3 FP32 bound while exposing upstream nonfinite values."""
    if limit is not None:
        mean, logvar = mean.float(), logvar.float()
        logvar = torch.where(torch.isfinite(logvar), logvar.clamp(-limit, limit), logvar)
    return mean, logvar


def sample_posterior(mean: Tensor, logvar: Tensor) -> Tensor:
    """Reparameterize without detaching the mean or log-variance gradient paths."""
    return mean + torch.randn_like(logvar) * torch.exp(0.5 * logvar)
