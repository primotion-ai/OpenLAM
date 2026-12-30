"""Shared Wan with native-command or frame-pair actions in OpenLAM slot order."""

import torch
from torch import nn
from torch.nn import functional as F

from ..wan.model import WanActionModel
from .media import WIDTHS


def action_loss(pred, target, cosine):
    return F.smooth_l1_loss(pred.float(), target.float()) + cosine * (
        1 - F.cosine_similarity(pred.float(), target.float(), dim=-1).mean()
    )


class Commands(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.heads = nn.ModuleDict(
            {
                src: nn.Sequential(
                    nn.Linear(dim, 256), nn.SiLU(), nn.Linear(256, 7 * width)
                )
                for src, dim in WIDTHS.items()
            }
        )

    def forward(self, source, controls):
        return self.heads[source](controls).unflatten(-1, (7, self.width))


class PackedWan(WanActionModel):
    def __init__(self, dit, width):
        super().__init__(dit, width * 4, dit.text_embedding[0].in_features)
        dit.requires_grad_(True).train()
        self.commands = Commands(width)
        self.motion_inputs = nn.Linear(dit.dim, 256)
        self.motion_queries = nn.Parameter(torch.empty(4, 256))
        self.pair_position = nn.Parameter(torch.empty(2, 256))
        nn.init.normal_(self.motion_queries, std=0.02)
        nn.init.normal_(self.pair_position, std=0.02)
        self.motion_attention = nn.MultiheadAttention(256, 4, batch_first=True)
        self.motion_output = nn.Linear(256, 7 * width)
        self.width = width
        self.features = None
        self.collect = False
        dit.head.register_forward_pre_hook(self._capture)

    def _capture(self, module, args):
        if self.collect:
            x = args[0]
            self.features = self.motion_inputs(x).reshape(
                x.shape[0], self.latent_times, -1, 256
            )

    def condition(self, actions):
        b, t, s, d = actions.shape
        packed = (
            actions.reshape(b, t // 4, 4, s, d)
            .transpose(2, 3)
            .reshape(b, t // 4, s, 4 * d)
        )
        return super().condition(packed)

    def route(self, target, ctrl, source, native, drop):
        if drop:
            return torch.zeros_like(target)
        return self.commands(source, ctrl) if native else target

    def forward(self, clean, target, ctrl, source, native, drop, sigma, noise, cfg):
        if isinstance(source, str):
            cond = self.route(target, ctrl, source, native, drop)
        else:
            cond = torch.cat([
                self.route(z, u, name, use_native, mask)
                for z, u, name, use_native, mask in zip(
                    target.split(1), ctrl, source, native, drop, strict=True
                )
            ])
        a = sigma.reshape(-1, 1, 1, 1, 1)
        noisy = (1 - a) * clean + a * noise
        noisy[:, :, 0] = clean[:, :, 0]
        self.collect = True
        self.latent_times = clean.shape[2]
        try:
            vel = super().forward(noisy, sigma, cond)
            h = self.features
        finally:
            self.features = None
            self.collect = False
        pairs = torch.cat(
            (h[:, :-1] + self.pair_position[0], h[:, 1:] + self.pair_position[1]), dim=2
        )
        pairs = pairs.flatten(0, 1)
        queries = self.motion_queries.expand(len(pairs), -1, -1)
        motion, _ = self.motion_attention(queries, pairs, pairs, need_weights=False)
        pred = self.motion_output(motion).reshape_as(target)
        flow = F.mse_loss(vel[:, :, 1:].float(), (noise - clean)[:, :, 1:].float())
        return flow + cfg["action_loss_weight"] * action_loss(
            pred, target, cfg["cosine_weight"]
        )

    @torch.no_grad()
    def rollout(self, first_latent, actions, noise, steps=50, guidance=3.0):
        """actions may be commands(source,u) or encoded reference-video slots. No target futures."""
        if steps < 1:
            raise ValueError("steps must be positive")
        state = noise.clone()
        state[:, :, 0] = first_latent
        for i in range(steps):
            sigma = state.new_full((len(state),), 1 - i / steps)
            velocity = super().forward(state, sigma, actions)
            if guidance != 1:
                null = super().forward(state, sigma, torch.zeros_like(actions))
                velocity = null + guidance * (velocity - null)
            state[:, :, 1:] -= velocity[:, :, 1:] / steps
        return state
