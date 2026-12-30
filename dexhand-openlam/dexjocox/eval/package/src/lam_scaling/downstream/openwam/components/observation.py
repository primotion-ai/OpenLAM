"""Current-frame observation encoding and explicit visual cross-attention."""

import torch
from torch import nn
from torch.nn import functional as F


class ObsEncoder(nn.Module):
    def __init__(self, out_dim=1024, width=512, layers=4, heads=8):
        super().__init__()
        self.patch = nn.Linear(48 * 2 * 2, width)
        self.row_position = nn.Parameter(torch.randn(12, width) * 0.02)
        self.col_position = nn.Parameter(torch.randn(10, width) * 0.02)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    width,
                    heads,
                    4 * width,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(layers)
            ]
        )
        self.norm = nn.LayerNorm(width)
        self.proj = nn.Linear(width, out_dim)

    def forward(self, latents):
        if latents.ndim != 5 or latents.shape[1:] != (48, 1, 24, 20):
            raise ValueError("Only current obs [B,48,1,24,20] accepted, never a future clip")
        x = latents[:, :, 0].reshape(-1, 48, 12, 2, 10, 2)
        x = x.permute(0, 2, 4, 1, 3, 5).reshape(-1, 120, 192)
        x = self.patch(x)
        position = (self.row_position[:, None] + self.col_position[None]).reshape(120, -1)
        x = x + position.to(x.dtype)
        for block in self.blocks:
            x = block(x)
        return self.proj(self.norm(x))


class ObsCrossAttention(nn.Module):
    """Independent trainable visual cross-attention; no noise added to context."""

    def __init__(self, dim, heads=8):
        super().__init__()
        if dim % heads:
            raise ValueError("Visual head count must divide stream width")
        (self.heads, self.head_dim) = (heads, dim // heads)
        (self.query_norm, self.context_norm) = (nn.LayerNorm(dim), nn.LayerNorm(dim))
        (self.q, self.k, self.v, self.out) = [nn.Linear(dim, dim) for _ in range(4)]
        self.gate = nn.Parameter(torch.tensor(0.1))

    def forward(self, x, context):

        def split(z):
            return z.reshape(z.shape[0], z.shape[1], self.heads, self.head_dim).transpose(1, 2)

        c = self.context_norm(context)
        (q, k, v) = (split(self.q(self.query_norm(x))), split(self.k(c)), split(self.v(c)))
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        y = y.transpose(1, 2).reshape(x.shape)
        return x + self.gate.to(x.dtype) * self.out(y)


@torch.no_grad()
def encode_current_canvas(vae, canvas):
    """Exact cached-canvas contract: uint8 [B,H=384,W=320,C=3], one time point.

    Use assemble_libero_canvas for raw cameras. VAE is a frozen external service,
    excluded from the trainable D3 model/checkpoint. No future frames accepted.
    """
    if canvas.dtype != torch.uint8 or canvas.ndim != 4 or canvas.shape[1:] != (384, 320, 3):
        raise ValueError("Expected current uint8 canvas [B,384,320,3]")
    if vae.training or any((p.requires_grad for p in vae.parameters())):
        raise ValueError("VAE must be frozen and in eval mode")
    device = next(vae.parameters()).device
    dtype = next(vae.parameters()).dtype
    x = canvas.to(device=device, dtype=torch.float32).permute(0, 3, 1, 2).unsqueeze(2)
    x = x.to(dtype) * (2.0 / 255.0) - 1.0
    z = vae.batch_encode(x, device=device)
    if z.shape != (canvas.shape[0], 48, 1, 24, 20):
        raise ValueError(f"Unexpected single-frame Wan VAE shape: {tuple(z.shape)}")
    return z.detach()


def assemble_libero_canvas(head, wrist):
    """Raw LIBERO camera uint8 HWC -> training-matched canvas (including 180° rotation)."""
    import numpy as np
    from openwam.dataloader.transforms.multiview import assemble_multiview_layout
    from PIL import Image

    from lam_scaling.downstream.openwam.data.legacy_video import LAYOUT

    frames = {}
    for cam, arr, size in zip(LAYOUT[:2], [head, wrist], [(320, 256), (160, 128)]):
        arr = np.asarray(arr)
        if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[-1] != 3:
            raise ValueError("Raw LIBERO cameras must be uint8 HWC")
        im = Image.fromarray(np.ascontiguousarray(arr[::-1, ::-1]))
        frames[cam] = im.resize(size, Image.Resampling.LANCZOS)
    return torch.from_numpy(
        np.array(assemble_multiview_layout(frames, LAYOUT, 384, 320))
    ).unsqueeze(0)
