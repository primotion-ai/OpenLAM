"""Frozen native VQ control used for the 3B action prediction experiments."""

import torch
from torch import Tensor, nn

from .blocks import patchify
from .lam import LatentActionModel


class VectorQuantizer(nn.Module):
    """Original nearest-code lookup, omitting the training-only commitment loss."""

    def __init__(self, size: int, width: int) -> None:
        super().__init__()
        self.width = width
        self.embedding = nn.Embedding(size, width)
        nn.init.uniform_(self.embedding.weight, -1.0 / size, 1.0 / size)

    def forward(self, latent: Tensor) -> tuple[Tensor, Tensor]:
        flat = latent.reshape(-1, self.width)
        weights = self.embedding.weight
        # Preserve the original operation order and autocast behavior at code boundaries.
        distances = torch.sum(flat**2, dim=1, keepdim=True) + torch.sum(weights**2, dim=1)
        distances = distances - 2 * torch.einsum("bd,dn->bn", flat, weights.transpose(0, 1))
        indices = torch.argmin(distances, dim=1)
        nearest = self.embedding(indices).view(latent.shape)
        quantized = latent + (nearest - latent).detach()
        return quantized, indices.reshape(latent.shape[:-1])


class VQ3B(LatentActionModel):
    """Encode the second frame's action slots with the learned 256-entry codebook."""

    def actions(self, patches: Tensor) -> tuple[Tensor, Tensor]:
        if patches.ndim != 4 or patches.shape[1] != 2:
            raise ValueError("VQ requires one directed frame pair")
        raw = self.backbone.to_codebook(self.encode_action_features(patches)).squeeze(1)
        return self.backbone.vector_quantizer(raw)

    def forward(self, rgb: Tensor) -> dict[str, Tensor]:
        size = self.config.model.image_size
        if rgb.ndim != 5 or rgb.shape[1:] != (2, 3, size, size):
            raise ValueError("VQ expects a directed RGB pair at the configured resolution")
        patches = patchify(rgb, self.config.model.patch_size)
        quantized, indices = self.actions(patches)
        return {
            "prediction": self.decode(quantized, patches[:, 0], size, size),
            "target": rgb[:, 1],
            "quantized": quantized,
            "indices": indices,
        }
