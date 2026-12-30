"""Readable ALAM transformer blocks retaining native state-dictionary names.

The explicit attention operation order is intentional: replacing it with SDPA
would change the numerical baseline and belongs in a separate measured change.
See THIRD_PARTY.md for source attribution.
"""

import math

import torch
from einops import rearrange
from torch import Tensor, nn


def patchify(rgb: Tensor, patch_size: int) -> Tensor:
    """Convert [B,T,C,H,W] to [B,T,patches,patch_height*patch_width*C]."""
    if rgb.ndim != 5 or rgb.shape[-2] % patch_size or rgb.shape[-1] % patch_size:
        raise ValueError("RGB windows must have exactly divisible image dimensions")
    return rearrange(rgb, "b t c (h p) (w q) -> b t (h w) (p q c)", p=patch_size, q=patch_size)


def unpatchify(patches: Tensor, patch_size: int, height: int, width: int) -> Tensor:
    """Invert patchify without silently cropping incomplete boundary patches."""
    return rearrange(
        patches,
        "b t (h w) (p q c) -> b t c (h p) (w q)",
        h=height // patch_size,
        w=width // patch_size,
        p=patch_size,
        q=patch_size,
    )


class PositionEncoding(nn.Module):
    """Device-aware sinusoidal positions; nonpersistent to preserve native checkpoints."""

    def __init__(self, width: int, length: int) -> None:
        super().__init__()
        self.width = width
        self.length = length
        self.register_buffer("pos_enc", torch.empty(length, width), persistent=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Recompute analytic buffers after meta-device materialization."""
        position = torch.arange(self.length, device=self.pos_enc.device).float().unsqueeze(1)
        exponent = torch.arange(0, self.width, 2, device=self.pos_enc.device).float()
        exponent = exponent * -(math.log(10000.0) / self.width)
        self.pos_enc[:, 0::2] = torch.sin(position * torch.exp(exponent))
        self.pos_enc[:, 1::2] = torch.cos(position * torch.exp(exponent))

    def forward(self, values: Tensor) -> Tensor:
        if values.shape[2] > self.length:
            raise ValueError("Token sequence exceeds configured positional capacity")
        return values + self.pos_enc[: values.shape[2]]


class TemporalRotary(nn.Module):
    """Rotate adjacent query/key channels at their frame positions."""

    def __init__(self, head_width: int) -> None:
        super().__init__()
        self.head_width = head_width
        self.register_buffer("freqs", torch.empty(head_width // 2))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        channels = torch.arange(0, self.head_width, 2, device=self.freqs.device).float()
        self.freqs.copy_(1.0 / (10000 ** (channels / self.head_width)))

    def forward(self, values: Tensor) -> Tensor:
        positions = torch.arange(values.shape[-2], device=values.device)
        angles = torch.outer(positions.float(), self.freqs.float()).repeat_interleave(2, -1)
        even, odd = values[..., 0::2], values[..., 1::2]
        rotated = torch.stack((-odd, even), dim=-1).flatten(-2)
        return (values * angles.cos() + rotated * angles.sin()).to(values.dtype)


class SelfAttention(nn.Module):
    """Native attention math, with optional causal masking on temporal sequences."""

    def __init__(self, width: int, heads: int, *, rotary: bool = False) -> None:
        super().__init__()
        self.heads = heads
        self.scale = (width // heads) ** -0.5
        self.to_q = nn.Linear(width, width, bias=False)
        self.to_k = nn.Linear(width, width, bias=False)
        self.to_v = nn.Linear(width, width, bias=False)
        self.to_out = nn.Sequential(nn.Linear(width, width), nn.Dropout(0.0))
        self.rotary_embedding = TemporalRotary(width // heads) if rotary else None

    def forward(self, values: Tensor, causal: bool = False) -> Tensor:
        query, key, value = (
            rearrange(layer(values), "b n (h d) -> b h n d", h=self.heads)
            for layer in (self.to_q, self.to_k, self.to_v)
        )
        if self.rotary_embedding is not None:
            query, key = self.rotary_embedding(query), self.rotary_embedding(key)
        length = query.shape[-2]
        bias = torch.zeros(length, length, dtype=query.dtype, device=query.device)
        if causal:
            allowed = torch.ones(length, length, dtype=torch.bool, device=query.device).tril()
            bias.masked_fill_(~allowed, float("-inf"))
        scores = query @ key.transpose(-2, -1) * self.scale
        scores += bias
        attended = torch.softmax(scores, dim=-1) @ value
        return self.to_out(rearrange(attended, "b h n d -> b n (h d)"))


def _feed_forward(width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(width, width * 4), nn.GELU(), nn.Dropout(0.0), nn.Linear(width * 4, width)
    )


class SpatioTemporalBlock(nn.Module):
    """Spatial attention, causal temporal attention, then a residual feed-forward block."""

    def __init__(self, width: int, heads: int, *, bidirectional_rotary: bool = False) -> None:
        super().__init__()
        self.spatial_attn = SelfAttention(width, heads)
        self.temporal_attn = SelfAttention(width, heads, rotary=bidirectional_rotary)
        self.causal = not bidirectional_rotary
        self.ffn = _feed_forward(width)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.norm3 = nn.LayerNorm(width)

    def forward(self, values: Tensor) -> Tensor:
        frames, tokens = values.shape[1:3]
        spatial = rearrange(values, "b t s e -> (b t) s e")
        spatial = spatial + self.spatial_attn(self.norm1(spatial))
        temporal = rearrange(spatial, "(b t) s e -> (b s) t e", t=frames)
        temporal = temporal + self.temporal_attn(self.norm2(temporal), causal=self.causal)
        values = rearrange(temporal, "(b s) t e -> b t s e", s=tokens)
        return values + self.ffn(self.norm3(values))


class SpatialBlock(nn.Module):
    """Decoder attention within each frame; no temporal mixing."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.spatial_attn = SelfAttention(width, heads)
        self.ffn = _feed_forward(width)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)

    def forward(self, values: Tensor) -> Tensor:
        frames = values.shape[1]
        spatial = rearrange(values, "b t s e -> (b t) s e")
        spatial = spatial + self.spatial_attn(self.norm1(spatial))
        values = rearrange(spatial, "(b t) s e -> b t s e", t=frames)
        return values + self.ffn(self.norm2(values))


class Transformer(nn.Module):
    """Shared encoder/decoder container, preserving the native module hierarchy."""

    def __init__(
        self,
        input_dim: int,
        width: int,
        output_dim: int,
        depth: int,
        heads: int,
        max_tokens: int,
        *,
        temporal: bool,
        bidirectional_rotary: bool = False,
    ) -> None:
        super().__init__()
        self.ffn = nn.Sequential(
            nn.LayerNorm(input_dim), nn.Linear(input_dim, width), nn.LayerNorm(width)
        )
        self.pos_enc = PositionEncoding(width, max_tokens)
        self.transformer_blocks = nn.ModuleList(
            SpatioTemporalBlock(width, heads, bidirectional_rotary=bidirectional_rotary)
            if temporal
            else SpatialBlock(width, heads)
            for _ in range(depth)
        )
        self.out = (
            nn.Identity() if temporal and not bidirectional_rotary else nn.Linear(width, output_dim)
        )

    def forward(self, values: Tensor) -> Tensor:
        values = self.pos_enc(self.ffn(values))
        for block in self.transformer_blocks:
            values = block(values)
        return self.out(values)
