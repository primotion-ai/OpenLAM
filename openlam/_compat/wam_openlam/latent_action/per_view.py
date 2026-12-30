"""Camera-specific linear heads. The sequence order is (time, camera)."""

import torch
from torch import nn

from .layout import VIEW_DIM, ViewLayout


class PerViewHeads(nn.Module):
    def __init__(self, hidden_dim: int, layout: ViewLayout):
        super().__init__()
        self.layout = layout
        self.encoders = nn.ModuleList(
            nn.Linear(VIEW_DIM, hidden_dim) for _ in layout.cameras
        )
        self.decoders = nn.ModuleList(
            nn.Linear(hidden_dim, VIEW_DIM) for _ in layout.cameras
        )

    def encode(self, noisy: torch.Tensor, available: torch.Tensor) -> torch.Tensor:
        # The packed cache and scheduler still carry native teacher coordinates.
        views = noisy.unflatten(-1, (self.layout.count, VIEW_DIM))
        hidden = torch.stack(
            [head(views[:, :, i]) for i, head in enumerate(self.encoders)], dim=2
        )
        return hidden.masked_fill(~available.unsqueeze(-1), 0).flatten(1, 2)

    def decode(self, hidden: torch.Tensor) -> torch.Tensor:
        views = hidden.unflatten(1, (-1, self.layout.count))
        return torch.cat(
            [head(views[:, :, i]) for i, head in enumerate(self.decoders)], dim=-1
        )

    @property
    def probe_weight(self):
        return self.encoders[0].weight
