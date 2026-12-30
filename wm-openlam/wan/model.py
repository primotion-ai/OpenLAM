"""Condition the frozen Wan2.2 TI2V backbone on a sequence of native V5 action tokens."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class WanActionModel(nn.Module):
    """Train only the action projection. Wan predicts the flow of future video latents."""

    def __init__(self, backbone: nn.Module, action_width: int, context_width: int):
        super().__init__()
        self.backbone = backbone.eval().requires_grad_(False)
        self.projection = nn.Sequential(
            nn.LayerNorm(action_width), nn.Linear(action_width, context_width)
        )
        self.slots = nn.Parameter(torch.zeros(7, context_width))

    def condition(self, actions):
        if actions.ndim != 4 or actions.shape[2] != 7:
            raise ValueError("Expected [batch, transitions, 7, slot_width]")
        tokens = self.projection(actions) + self.slots
        time = torch.arange(tokens.shape[1], device=tokens.device).float()
        freq = torch.arange(0, tokens.shape[-1], 2, device=tokens.device).float()
        phase = time[:, None] * torch.exp(-freq * math.log(10000) / tokens.shape[-1])
        position = torch.stack([phase.sin(), phase.cos()], dim=-1).flatten(-2)
        return (tokens + position[None, :, None, :]).flatten(1, 2)

    def forward(self, video, sigma, actions):
        """video [B,C,Fz,H,W] includes the clean first frame. sigma is noise fraction [B]."""
        b, _, frames, h, w = video.shape
        if (
            frames < 2
            or h % 2
            or w % 2
            or sigma.shape != (b,)
            or actions.shape[0] != b
            or actions.shape[1] != 4 * (frames - 1)
        ):
            raise ValueError("Expected a Wan clip of 4k+1 RGB frames with every transition")
        seq = frames * (h // 2) * (w // 2)
        t = (sigma * 1000)[:, None].expand(b, seq).clone()
        t[:, : seq // frames] = 0
        context = self.condition(actions)
        if context.shape[1] > self.backbone.text_len:
            raise ValueError("Action sequence exceeds the frozen cross-attention context")
        raw = self.backbone(list(video.unbind()), t=t, context=list(context.unbind()), seq_len=seq)
        return torch.stack(raw)

    def flow_loss(self, clean, actions, noise, sigma):
        alpha = sigma.reshape(-1, 1, 1, 1, 1)
        noisy = (1 - alpha) * clean + alpha * noise
        noisy[:, :, 0] = clean[:, :, 0]
        predicted = self(noisy, sigma, actions)
        return F.mse_loss(predicted[:, :, 1:].float(), (noise - clean)[:, :, 1:].float())

    @torch.inference_mode()
    def transfer(self, first_latent, actions, noise, steps=30):
        """Generate target futures using source actions, target frame zero, and fixed noise."""
        if steps < 1 or first_latent.shape != noise[:, :, 0].shape:
            raise ValueError("Invalid target-first latent or integration steps")
        state = noise.clone()
        state[:, :, 0] = first_latent
        for i in range(steps):
            sigma = state.new_full((len(state),), 1 - i / steps)
            velocity = self(state, sigma, actions)
            state[:, :, 1:] -= velocity[:, :, 1:] / steps
        return state
