"""Linear heads for ordered native teacher coordinates."""
import torch
from torch import nn

from .layout import ViewLayout

STEPS, CAMERAS, SLOTS, FEATURE = 32, ViewLayout().count, 7, 1024
VIEW = SLOTS * FEATURE
HIDDEN = 4096
LA_DIM = CAMERAS * VIEW


class ConcatHeads(nn.Module):
    def __init__(self, hidden_dim=HIDDEN, layout=ViewLayout()):
        super().__init__()
        self.layout = layout
        self.encoder = nn.Linear(layout.dim, hidden_dim)
        self.camera_embedding = nn.Linear(layout.count, hidden_dim, bias=False)
        self.decoder = nn.Linear(hidden_dim, layout.dim)

    @property
    def probe_weight(self):
        return self.encoder.weight

    def encode(self, noisy, camera_valid):
        if noisy.shape[1:] != (STEPS, self.layout.dim) or camera_valid.shape != (*noisy.shape[:2], self.layout.count):
            raise ValueError(f"Teacher or camera mask does not match {self.layout.cameras}")
        views = noisy.unflatten(-1, (self.layout.count, VIEW))
        flat = views.masked_fill(~camera_valid[..., None], 0).flatten(-2)
        hidden = self.encoder(flat) + self.camera_embedding(camera_valid.to(dtype=noisy.dtype))
        return hidden.masked_fill(~camera_valid.any(-1, keepdim=True), 0)

    def decode(self, hidden):
        return self.decoder(hidden)


def joint_mask(base, video, action, valid, *, modality_causal=False, full_mutual=False,
               video_la_mutual=False):
    """Insert LA between video and action; only valid LA steps can supply K/V."""
    if sum((modality_causal, full_mutual, video_la_mutual)) > 1:
        raise ValueError("Choose exactly one cross-modal attention mode")
    steps = valid.shape[1]
    total = video + steps + action
    if base.shape != (video + action, video + action) or base.dtype != torch.bool:
        raise ValueError("Unexpected video/action attention mask")
    indices = torch.arange(video + action, device=base.device)
    indices[video:] += steps
    mask = base.new_ones(total, total)
    mask[indices[:, None], indices[None, :]] = base
    mask[video:video + steps, :video] = base[video:video + 1, :video]
    mask[:video, video:video + steps] = base[:video, video:video + 1]
    if full_mutual:
        # Include the conditioning-frame queries in cross-stream attention.
        # Keep the native video/video and action/action masks intact.
        mask[:video, video:] = True
        mask[video:, :video] = True
    elif video_la_mutual:
        # V <-> LA, then (V, LA) -> A. Rows are queries; columns are keys.
        # Include conditioning-frame queries in V/LA cross-attention, just as
        # full_mutual does. Keep the inherited V/V first-frame mask untouched.
        # Close BOTH A -> V and A -> LA, including indirect multi-layer paths.
        mask[:video, video:video + steps] = True
        mask[video:video + steps, :video] = True
        mask[:video + steps, video + steps:] = False
        mask[video + steps:, :video + steps] = True
    elif modality_causal:
        # P2 block order: video prefix, all LA, all actions. Also close the
        # indirect path action -> video -> LA across successive layers.
        mask[:video, video:] = False
        mask[video:video + steps, video + steps:] = False
    keys = valid.new_ones(valid.shape[0], total)
    keys[:, video:video + steps] = valid.any(-1)
    return mask[None, None] & keys[:, None, None, :]
