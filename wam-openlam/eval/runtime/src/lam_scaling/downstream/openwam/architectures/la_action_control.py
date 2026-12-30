"""Text/state-only LA–Action control."""

import copy

import torch
from openwam.model.architectures.base import BaseWAMArchitecture
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from lam_scaling.downstream.openwam.objectives.flow_matching import (
    control_loss,
)

from .attention import attention_mask


class LAActionControl(nn.Module):
    _append_proprio_context_token = BaseWAMArchitecture._append_proprio_context_token
    _compute_action_loss = BaseWAMArchitecture._compute_action_loss
    _resolve_inactive_action_dims = BaseWAMArchitecture._resolve_inactive_action_dims

    def __init__(self, action, la, proprio_encoder=None, valid_la_dims=1792):
        super().__init__()
        (self.action_backbone, self.la_backbone) = (action, la)
        self.proprio_encoder = proprio_encoder
        self._use_proprioception_context = proprio_encoder is not None
        self.proprio_dim = proprio_encoder.in_features if proprio_encoder is not None else 0
        self.normalizer = None
        mask = torch.zeros(1, 8, 2688, dtype=torch.bool)
        mask[..., :valid_la_dims] = True
        self.register_buffer("_la_valid", mask)
        assert action.dim == la.dim and action.num_layers == la.num_layers
        assert action.num_heads == la.num_heads and action.head_dim == la.head_dim
        assert not set(map(id, action.parameters())) & set(map(id, la.parameters()))

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    @property
    def action_dim(self):
        return self.action_backbone.action_dim

    def init_training_schedulers(self, n=1000):
        for bb in (self.action_backbone, self.la_backbone):
            bb.scheduler.set_timesteps(n, shift=bb.shift_action or 5.0, training=True)

    def forward(
        self,
        noisy_actions,
        action_timestep,
        *,
        noisy_la,
        context,
        proprio=None,
        proprio_mask=None,
        context_mask=None,
        seq_lens=None,
        use_gradient_checkpointing=False,
    ):
        if noisy_actions.shape[1:] != (32, 80) or noisy_la.shape[1:] != (8, 2688):
            raise ValueError("Expected action [B,32,80], LA [B,8,2688]")
        inputs = dict(context=context, context_mask=context_mask, seq_lens=seq_lens)
        if proprio_mask is not None:
            inputs["_proprio_sample_mask"] = proprio_mask
        inputs = self._append_proprio_context_token(inputs, proprio)
        (context, cm) = (inputs["context"], inputs.get("context_mask"))
        if cm is None and seq_lens is not None:
            cm = torch.arange(context.shape[1], device=context.device)[None] < seq_lens[:, None]
        (ab, lb) = (self.action_backbone, self.la_backbone)
        noisy_la = noisy_la.masked_fill(~self._la_valid, 0)
        ast = ab.prepare_state(noisy_actions, action_timestep, context=context, context_mask=cm)
        ls = lb.prepare_state(noisy_la, action_timestep, context=context, context_mask=cm)
        mask = attention_mask(noisy_actions.device, getattr(self, "attention_preset", "oneway"))
        for layer in range(ab.num_layers):

            def step(xl, xa, layer=layer, ls=ls, ast=ast):
                (ll, aa) = (copy.copy(ls), copy.copy(ast))
                (ll.payload, aa.payload) = (copy.copy(ls.payload), copy.copy(ast.payload))
                (ll.payload.x_action, aa.payload.x_action) = (xl, xa)
                (ql, kl, vl, pl) = lb.pre_attn_at_layer(layer, ll)
                (qa, ka, va, pa) = ab.pre_attn_at_layer(layer, aa)
                (q, k, v) = [torch.cat(parts, dim=1) for parts in ((ql, qa), (kl, ka), (vl, va))]

                def heads(x):
                    return x.reshape(x.shape[0], 64, ab.num_heads, ab.head_dim).transpose(1, 2)

                mixed = F.scaled_dot_product_attention(heads(q), heads(k), heads(v), attn_mask=mask)
                (ol, oa) = mixed.transpose(1, 2).reshape(q.shape).split(32, dim=1)
                ll = lb.post_attn_at_layer(layer, ll, ol.contiguous(), pl)
                aa = ab.post_attn_at_layer(layer, aa, oa.contiguous(), pa)
                return (ll.payload.x_action, aa.payload.x_action)

            args = (ls.payload.x_action, ast.payload.x_action)
            hidden = (
                checkpoint(step, *args, use_reentrant=False)
                if self.training and use_gradient_checkpointing
                else step(*args)
            )
            (ls, ast) = (copy.copy(ls), copy.copy(ast))
            (ls.payload, ast.payload) = (copy.copy(ls.payload), copy.copy(ast.payload))
            (ls.payload.x_action, ast.payload.x_action) = hidden
        ap = ab.extract_prediction(ast)
        lp = lb.extract_prediction(ls).masked_fill(~self._la_valid, 0)
        return (ap, lp)

    @torch.no_grad()
    def sample_preprocessed(self, inputs, steps=20, seed=42, active_action_mask=None):
        """No RGB, video latents, future actions or B0 labels accepted at inference."""
        if set(inputs) - {"context", "context_mask", "seq_lens", "proprio", "proprio_mask"}:
            raise ValueError("Inference accepts only text and current proprioception")
        if steps <= 0:
            raise ValueError("steps must be positive")
        b = inputs["context"].shape[0]
        gen = torch.Generator(device=self.device).manual_seed(seed)
        a0 = torch.randn(b, 32, 80, device=self.device, dtype=self.dtype, generator=gen)
        a = a0.clone()
        latent = torch.randn(b, 8, 2688, device=self.device, dtype=self.dtype, generator=gen)
        latent.masked_fill_(~self._la_valid, 0)
        inactive = self._resolve_inactive_action_dims(active_action_mask, self.device)
        sigmas = torch.linspace(1, 0, steps + 1, device=self.device)
        shift = self.action_backbone.shift_action or 5.0
        sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        for i in range(steps):
            t = (sigmas[i] * 1000).to(self.dtype).expand(b)
            (ap, lp) = self(a, t, noisy_la=latent, **inputs)
            delta = (sigmas[i + 1] - sigmas[i]).to(self.dtype)
            a = a + delta * ap
            latent = (latent + delta * lp).masked_fill(~self._la_valid, 0)
            if inactive is not None:
                a[..., inactive] = sigmas[i + 1].to(self.dtype) * a0[..., inactive]
        return dict(actions=a, latent_actions=latent)

    compute_loss = control_loss
