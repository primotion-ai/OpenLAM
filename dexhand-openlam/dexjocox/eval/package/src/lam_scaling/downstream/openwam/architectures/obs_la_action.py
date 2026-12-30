"""Two observed-image architectures with different conditioning placement."""

import copy
import math

import torch
from openwam.model.architectures.base import BaseWAMArchitecture
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from lam_scaling.downstream.openwam.components.observation import ObsCrossAttention, ObsEncoder
from lam_scaling.downstream.openwam.objectives.flow_matching import (
    separate_obs_loss,
    unified_obs_loss,
)

from .attention import attention_mask


class SeparateObsLAAction(nn.Module):
    _append_proprio_context_token = BaseWAMArchitecture._append_proprio_context_token
    _compute_action_loss = BaseWAMArchitecture._compute_action_loss
    _resolve_inactive_action_dims = BaseWAMArchitecture._resolve_inactive_action_dims

    def __init__(
        self,
        action,
        la,
        proprio_encoder=None,
        valid_la_dims=1792,
        obs_width=512,
        obs_layers=4,
        obs_heads=8,
        visual_heads=8,
    ):
        super().__init__()
        (self.action_backbone, self.la_backbone) = (action, la)
        self.obs_encoder = ObsEncoder(action.dim, obs_width, obs_layers, obs_heads)
        self.la_visual = nn.ModuleList(
            [ObsCrossAttention(action.dim, visual_heads) for _ in range(action.num_layers)]
        )
        self.action_visual = nn.ModuleList(
            [ObsCrossAttention(action.dim, visual_heads) for _ in range(action.num_layers)]
        )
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
        obs_latents=None,
        obs_context=None,
        proprio=None,
        proprio_mask=None,
        context_mask=None,
        seq_lens=None,
        use_gradient_checkpointing=False,
    ):
        if noisy_actions.shape[1:] != (32, 80) or noisy_la.shape[1:] != (8, 2688):
            raise ValueError("Expected action [B,32,80], LA [B,8,2688]")
        if (obs_latents is None) == (obs_context is None):
            raise ValueError(
                "Exactly one of current obs_latents or encoded obs_context is required"
            )
        vision = self.obs_encoder(obs_latents) if obs_context is None else obs_context
        if vision.shape != (noisy_actions.shape[0], 120, self.action_backbone.dim):
            raise ValueError("Invalid current observation context")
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

            def step(xl, xa, vision, layer=layer, ls=ls, ast=ast):
                (ll, aa) = (copy.copy(ls), copy.copy(ast))
                (ll.payload, aa.payload) = (copy.copy(ls.payload), copy.copy(ast.payload))
                ll.payload.x_action = self.la_visual[layer](xl, vision)
                aa.payload.x_action = self.action_visual[layer](xa, vision)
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

            args = (ls.payload.x_action, ast.payload.x_action, vision)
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
        """Require a single current VAE latent; never accept future labels or video clips."""
        if set(inputs) - {
            "context",
            "context_mask",
            "seq_lens",
            "proprio",
            "proprio_mask",
            "obs_latents",
        }:
            raise ValueError("Inference accepts only current obs latent, text and proprioception")
        if steps <= 0:
            raise ValueError("steps must be positive")
        inputs = dict(inputs)
        if "obs_latents" not in inputs:
            raise ValueError("Missing current image observation")
        inputs["obs_context"] = self.obs_encoder(inputs.pop("obs_latents"))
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

    compute_loss = separate_obs_loss


class UnifiedObsLAAction(nn.Module):
    _append_proprio_context_token = BaseWAMArchitecture._append_proprio_context_token
    _compute_action_loss = BaseWAMArchitecture._compute_action_loss
    _resolve_inactive_action_dims = BaseWAMArchitecture._resolve_inactive_action_dims

    def __init__(
        self,
        action,
        la,
        proprio_encoder=None,
        valid_la_dims=1792,
        obs_width=512,
        obs_layers=4,
        obs_heads=8,
    ):
        super().__init__()
        (self.action_backbone, self.la_backbone) = (action, la)
        if action.text_dim != la.text_dim:
            raise ValueError("LA/Action raw condition widths must match")
        self.context_dim = action.text_dim
        self.obs_encoder = ObsEncoder(self.context_dim, obs_width, obs_layers, obs_heads)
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

    def prepare_condition(
        self,
        context,
        *,
        obs_latents=None,
        obs_context=None,
        proprio=None,
        proprio_mask=None,
        context_mask=None,
        seq_lens=None,
    ):
        """Pack [text tokens, state token, 120 Obs tokens] for ONE cross-attention.

        All are clean conditions, independent of noisy LA/Action. Text padding
        stays masked even though valid state/Obs tokens follow it (non-prefix mask).
        """
        if context.ndim != 3 or context.shape[-1] != self.context_dim:
            raise ValueError("Invalid raw text context width")
        if (obs_latents is None) == (obs_context is None):
            raise ValueError("Exactly one current obs_latents or obs_context is required")
        vision = self.obs_encoder(obs_latents) if obs_context is None else obs_context
        if vision.shape != (context.shape[0], 120, self.context_dim):
            raise ValueError("Obs context must be [B,120,text_dim]")
        (b, length) = context.shape[:2]
        if context_mask is None:
            if seq_lens is None:
                context_mask = torch.ones(b, length, dtype=torch.bool, device=context.device)
            else:
                if seq_lens.shape != (b,) or (seq_lens < 0).any() or (seq_lens > length).any():
                    raise ValueError("Invalid text seq_lens")
                context_mask = (
                    torch.arange(length, device=context.device)[None]
                    < seq_lens.to(context.device)[:, None]
                )
        if context_mask.shape != (b, length) or context_mask.dtype != torch.bool:
            raise ValueError("context_mask must be bool [B,L]")
        inputs = dict(context=context, context_mask=context_mask.to(context.device))
        if proprio_mask is not None:
            inputs["_proprio_sample_mask"] = proprio_mask
        inputs = self._append_proprio_context_token(inputs, proprio)
        inputs["context"] = torch.cat([inputs["context"], vision.to(context.dtype)], dim=1)
        obs_mask = torch.ones(b, 120, dtype=torch.bool, device=context.device)
        inputs["context_mask"] = torch.cat([inputs["context_mask"], obs_mask], dim=1)
        return inputs

    def forward(
        self,
        noisy_actions,
        action_timestep,
        *,
        noisy_la,
        la_timestep,
        context,
        obs_latents=None,
        obs_context=None,
        proprio=None,
        proprio_mask=None,
        context_mask=None,
        seq_lens=None,
        use_gradient_checkpointing=False,
    ):
        if noisy_actions.shape[1:] != (32, 80) or noisy_la.shape[1:] != (8, 2688):
            raise ValueError("Expected action [B,32,80], LA [B,8,2688]")
        if (
            action_timestep.shape != (noisy_actions.shape[0],)
            or la_timestep.shape != action_timestep.shape
        ):
            raise ValueError("Separate action_timestep and la_timestep must each be [B]")
        condition = self.prepare_condition(
            context,
            obs_latents=obs_latents,
            obs_context=obs_context,
            proprio=proprio,
            proprio_mask=proprio_mask,
            context_mask=context_mask,
            seq_lens=seq_lens,
        )
        (context, cm) = (condition["context"], condition["context_mask"])
        (ab, lb) = (self.action_backbone, self.la_backbone)
        noisy_la = noisy_la.masked_fill(~self._la_valid, 0)
        ast = ab.prepare_state(noisy_actions, action_timestep, context=context, context_mask=cm)
        ls = lb.prepare_state(noisy_la, la_timestep, context=context, context_mask=cm)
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
    def sample_preprocessed(
        self, inputs, steps=20, seed=42, active_action_mask=None, action_shift=None, la_shift=1.0
    ):
        """Require a single current VAE latent; never accept future labels or video clips."""
        if set(inputs) - {
            "context",
            "context_mask",
            "seq_lens",
            "proprio",
            "proprio_mask",
            "obs_latents",
        }:
            raise ValueError("Inference accepts only current obs latent, text and proprioception")
        if steps <= 0:
            raise ValueError("steps must be positive")
        action_shift = (
            self.action_backbone.shift_action or 5.0 if action_shift is None else action_shift
        )
        if any((not math.isfinite(s) or s <= 0 for s in (action_shift, la_shift))):
            raise ValueError("Both inference shifts must be finite and positive")
        inputs = dict(inputs)
        if "obs_latents" not in inputs:
            raise ValueError("Missing current image observation")
        inputs["obs_context"] = self.obs_encoder(inputs.pop("obs_latents"))
        b = inputs["context"].shape[0]
        gen = torch.Generator(device=self.device).manual_seed(seed)
        a0 = torch.randn(b, 32, 80, device=self.device, dtype=self.dtype, generator=gen)
        a = a0.clone()
        latent = torch.randn(b, 8, 2688, device=self.device, dtype=self.dtype, generator=gen)
        latent.masked_fill_(~self._la_valid, 0)
        inactive = self._resolve_inactive_action_dims(active_action_mask, self.device)
        grid = torch.linspace(1, 0, steps + 1, device=self.device)
        sigmas = action_shift * grid / (1 + (action_shift - 1) * grid)
        la_sigmas = la_shift * grid / (1 + (la_shift - 1) * grid)
        for i in range(steps):
            t = (sigmas[i] * 1000).to(self.dtype).expand(b)
            lt = (la_sigmas[i] * 1000).to(self.dtype).expand(b)
            (ap, lp) = self(a, t, noisy_la=latent, la_timestep=lt, **inputs)
            delta = (sigmas[i + 1] - sigmas[i]).to(self.dtype)
            la_delta = (la_sigmas[i + 1] - la_sigmas[i]).to(self.dtype)
            a = a + delta * ap
            latent = (latent + la_delta * lp).masked_fill(~self._la_valid, 0)
            if inactive is not None:
                a[..., inactive] = sigmas[i + 1].to(self.dtype) * a0[..., inactive]
        return dict(actions=a, latent_actions=latent)

    compute_loss = unified_obs_loss
