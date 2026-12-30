"""Raw and projected flow spaces with explicit temporal-token geometry."""

import copy

import torch
from torch import nn


class ExpandSlots(nn.Module):
    def __init__(self, width, gap=16):
        super().__init__()
        self.gap = gap
        self.blocks = 32 // gap
        self.width = width
        self.proj = nn.Linear(2688, gap * width)

    def forward(self, x):
        if tuple(x.shape[1:]) != (self.blocks, 2688):
            raise ValueError(f"gap{self.gap} requires [B,{self.blocks},2688], got {tuple(x.shape)}")
        return self.proj(x).reshape(x.shape[0], 32, self.width)


class MergeSlots(nn.Module):
    def __init__(self, width, gap=16):
        super().__init__()
        self.gap = gap
        self.blocks = 32 // gap
        self.width = width
        self.proj = nn.Linear(gap * width, 2688)

    def forward(self, x):
        if tuple(x.shape[1:]) != (32, self.width):
            raise ValueError(f"Invalid LA slots {x.shape}")
        return self.proj(x.reshape(x.shape[0], self.blocks, self.gap * self.width))


class LatentActionProjector(nn.Module):
    """Fuse three views, then predict four 80-D steps per latent interval."""

    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2688, 1024), nn.GELU(), nn.Linear(1024, 320))

    def forward(self, x):
        if x.shape[1:] == (8, 3, 7, 128):
            x = x.reshape(x.shape[0], 8, 2688)
        if x.shape[1:] != (8, 2688):
            raise ValueError(f"LA expected B,8,2688: {x.shape}")
        return self.mlp(x).reshape(x.shape[0], 32, 80)


class TokenMLP(nn.Module):
    """Project each temporal block independently, preserving the declared token count."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, tokens: int = 8):
        super().__init__()
        if tokens not in (8, 32):
            raise ValueError("TokenMLP supports eight interval or 32 per-frame tokens")
        self.input_dim = input_dim
        self.tokens = tokens
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Keep batch and temporal axes; never expand a block into four slots."""
        if x.ndim != 3 or tuple(x.shape[1:]) != (self.tokens, self.input_dim):
            raise ValueError(f"Expected [B,{self.tokens},{self.input_dim}], got {tuple(x.shape)}")
        return self.mlp(x)


def mapped_la_mask(mask, batch, device):
    """A fused step is valid if any source feature/view in its interval is valid."""
    if mask is None:
        return None
    mask = mask.to(device).bool()
    if mask.ndim == 5:
        mask = mask.reshape(mask.shape[0], 8, 2688)
    raw = torch.broadcast_to(mask, (batch, 8, 2688))
    return raw.any(dim=-1, keepdim=True).repeat_interleave(4, dim=1).expand(batch, 32, 80)


def projected_token_mask(
    mask: torch.Tensor | None, batch: int, width: int, device: torch.device, tokens: int = 8
) -> torch.Tensor | None:
    """Map raw validity to projected tokens, without changing the temporal axis.

    A token is valid if any input coordinate is valid. Invalid raw coordinates
    must be zeroed before projection; wholly invalid tokens are zeroed after it
    so learned MLP biases cannot turn padded tail intervals into targets.
    """
    if mask is None:
        return None
    raw = mask.to(device).bool()
    if raw.ndim == 5:
        raw = raw.reshape(raw.shape[0], tokens, 2688)
    raw = torch.broadcast_to(raw, (batch, tokens, 2688))
    return raw.any(dim=-1, keepdim=True).expand(batch, tokens, width)


def make_la(action, representation="raw_slots", gap=4):
    """Independent branch; preserve historical initialization order and parameter names."""
    if gap not in (4, 16) and not (representation in {"projected_frame_tokens_mlp", "native_frame_linear"} and gap == 1):
        raise ValueError("Only audited gap4/gap16 supported")
    branch = copy.deepcopy(action)
    if representation == "native_frame_linear":
        branch.action_dim = 2688
        branch.action_encoder = nn.Linear(2688, action.dim)
        branch.action_decoder = nn.Linear(action.dim, 2688)
    elif representation == "raw_slots":
        branch.action_dim = 2688
        branch.action_encoder = ExpandSlots(action.dim, gap)
        branch.action_decoder = MergeSlots(action.dim, gap)
    elif representation == "mapped_flow":
        if gap != 4:
            raise ValueError("Mapped-flow requires gap4")
        branch.target_projector = LatentActionProjector()
    elif representation == "raw_tokens_mlp":
        if gap != 4:
            raise ValueError("Direct eight-token MLP requires gap4")
        branch.action_dim = 2688
        branch.action_encoder = TokenMLP(2688, action.dim, action.dim)
        branch.action_decoder = TokenMLP(action.dim, action.dim, 2688)
    elif representation in {"projected_tokens_mlp", "projected_frame_tokens_mlp"}:
        tokens = 32 if representation in {"projected_frame_tokens_mlp", "native_frame_linear"} else 8
        if gap not in ((1, 4) if tokens == 32 else (4,)):
            raise ValueError("Unsupported projected-token pair gap")
        branch.action_dim = action.dim
        branch.target_projector = TokenMLP(2688, action.dim, action.dim, tokens=tokens)
        # Noise is already in the MoT residual width; no post-noise projection.
        branch.action_encoder = nn.Identity()
        branch.action_decoder = TokenMLP(action.dim, action.dim, action.dim, tokens=tokens)
    else:
        raise ValueError(representation)
    ref = next(action.parameters())
    return branch.to(device=ref.device, dtype=ref.dtype)
