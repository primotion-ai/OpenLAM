"""Video/LA/Action composition preserving historical checkpoint keys."""

import copy

import torch
from openwam.model.architectures.dual_system.joint_self_attn import DualSystemSelfAttnArchitecture
from openwam.model.kernels.attention import sdpa
from torch.utils.checkpoint import checkpoint

from lam_scaling.downstream.openwam.components.latent_action import (
    make_la,
    mapped_la_mask,
    projected_token_mask,
)
from lam_scaling.downstream.openwam.objectives.flow_matching import (
    mapped_stream_loss,
    raw_stream_loss,
)

from lam_scaling.downstream.openwam.architectures.attention import joint_mask


class VideoLAAction(DualSystemSelfAttnArchitecture):
    """Three-stream architecture constructed normally through the foundation factory."""

    def configure_method(self, config):
        """Attach an independently owned LA branch after foundation weights are loaded."""
        self.attention_preset = config.attention
        self.independent_times = config.independent_times
        self.la_representation = config.representation
        self.la_pair_gap = config.gap
        self.la_shape = (
            (32, 80) if config.representation == "mapped_flow" else (32 // config.gap, 2688)
        )
        if config.representation == "projected_tokens_mlp":
            self.la_shape = (8, self.action_backbone.dim)
        elif config.representation == "native_frame_linear":
            self.la_shape = (32, 2688)
        elif config.representation == "projected_frame_tokens_mlp":
            self.la_shape = (32, self.action_backbone.dim)
        self.la_backbone = make_la(self.action_backbone, config.representation, config.gap)
        self.la_backbone.requires_grad_(True)
        if config.valid_la_dims < 2688:
            blocks = (
                32 if config.representation == "projected_frame_tokens_mlp" else 32 // config.gap
            )
            mask = torch.zeros(1, blocks, 2688, dtype=torch.bool, device=self.device)
            mask[..., : config.valid_la_dims] = True
            self.register_buffer("_v1_la_valid", mask)

    @property
    def backbones(self):
        """Include LA in the native device, dtype and scheduler lifecycle."""
        result = super().backbones
        if getattr(self, "la_backbone", None) is not None:
            result["la_backbone"] = self.la_backbone
        return result

    def set_dtype_device(self, dtype, device):
        """Move every stream and its nonfloating validity buffer together."""
        super().set_dtype_device(dtype, device)
        if "_v1_la_valid" in self._buffers:
            self._v1_la_valid = self._v1_la_valid.to(device=device)

    def generate(self, *args, **kwargs):
        raise RuntimeError("Use the three-stream policy sampler, not native two-stream generate")

    def compute_loss(self, **inputs):
        blocks = (
            32 if self.la_representation in {"projected_frame_tokens_mlp", "native_frame_linear"} else 32 // self.method_gap
        )
        if tuple(inputs["la_targets"].shape[1:]) != (blocks, 2688):
            raise ValueError("Teacher block geometry does not match recipe")
        fn = mapped_stream_loss if self.la_representation == "mapped_flow" else raw_stream_loss
        return fn(self, **inputs)

    @property
    def method_gap(self):
        if self.la_representation in {"projected_frame_tokens_mlp", "native_frame_linear"}:
            return self.la_pair_gap
        return 4 if self.la_representation == "mapped_flow" else 32 // self.la_shape[0]

    def forward(
        self,
        noisy_actions,
        action_timestep,
        *,
        noisy_la=None,
        la_timestep=None,
        proprio=None,
        use_gradient_checkpointing=False,
        use_gradient_checkpointing_offload=False,
        **inputs,
    ):
        if noisy_la is None or noisy_actions is None:
            raise ValueError("V1 requires three noisy streams")
        if noisy_actions.shape[1:] != (32, 80):
            raise ValueError("Original action B,32,80 required")
        if self.la_representation in {"projected_tokens_mlp", "projected_frame_tokens_mlp", "native_frame_linear"} and (
            noisy_la.ndim != 3 or tuple(noisy_la.shape) != (noisy_actions.shape[0], *self.la_shape)
        ):
            raise ValueError(
                f"Projected LA noisy state must be [B,{self.la_shape[0]},{self.la_shape[1]}]"
            )
        if use_gradient_checkpointing_offload:
            raise ValueError(
                "V1 uses ordinary nonreentrant checkpointing; CPU activation offload not implemented"
            )
        (vb, ab, lb) = (self.video_backbone, self.action_backbone, self.la_backbone)
        la_valid_steps = inputs.pop("la_valid_steps", None)
        inputs = self._append_proprio_context_token(dict(inputs), proprio)
        context = inputs.get("context")
        cm = inputs.get("context_mask")
        if cm is None and inputs.get("seq_lens") is not None:
            cm = (
                torch.arange(context.shape[1], device=context.device)[None, :]
                < inputs["seq_lens"][:, None]
            )
        inputs.setdefault("force_per_token_t_mod", True)
        inputs.setdefault("zero_clean_prefix_t_mod", True)
        vs = vb.prepare(
            use_gradient_checkpointing=False, use_gradient_checkpointing_offload=False, **inputs
        )
        ast = ab.prepare_state(noisy_actions, action_timestep, context=context, context_mask=cm)
        ls = lb.prepare_state(noisy_la, la_timestep, context=context, context_mask=cm)
        sv = vs.hidden_states.shape[1]
        tpf = self._mot_driver._video_tokens_per_frame(vs)
        if sv != 360 or vs.hidden_states.shape[-1] != 3072:
            if not getattr(self, "allow_tiny_test", False):
                raise ValueError(f"V1 video contract violated {vs.hidden_states.shape}")
        sl = ls.payload.x_action.shape[1]
        sa = ast.payload.x_action.shape[1]
        mask = joint_mask(vb, sv, sa, sl, tpf, vs.hidden_states.device, self.attention_preset, la_valid_steps)
        for layer in range(vb.num_layers):

            def step(xv, xl, xa, layer=layer, vs=vs, ls=ls, ast=ast):
                vv = copy.copy(vs)
                ll = copy.copy(ls)
                aa = copy.copy(ast)
                ll.payload = copy.copy(ls.payload)
                aa.payload = copy.copy(ast.payload)
                vv.hidden_states = xv
                ll.payload.x_action = xl
                aa.payload.x_action = xa
                (qv, kv, vv_, pv) = vb.pre_attn_at_layer(layer, vv)
                (ql, kl, vl, pl) = lb.pre_attn_at_layer(layer, ll)
                (qa, ka, va, pa) = ab.pre_attn_at_layer(layer, aa)
                (q, k, v) = [
                    torch.cat(parts, dim=1) for parts in ((qv, ql, qa), (kv, kl, ka), (vv_, vl, va))
                ]
                heads = ab.num_heads

                def split_heads(x):
                    return x.reshape(x.shape[0], x.shape[1], heads, -1).transpose(1, 2)

                out = sdpa(split_heads(q), split_heads(k), split_heads(v), attn_mask=mask)
                out = out.transpose(1, 2).reshape(q.shape)
                (ov, ol, oa) = out.split((sv, sl, sa), dim=1)
                vv = vb.post_attn_at_layer(layer, vv, ov.contiguous(), pv)
                ll = lb.post_attn_at_layer(layer, ll, ol.contiguous(), pl)
                aa = ab.post_attn_at_layer(layer, aa, oa.contiguous(), pa)
                return (vv.hidden_states, ll.payload.x_action, aa.payload.x_action)

            args = (vs.hidden_states, ls.payload.x_action, ast.payload.x_action)
            execute = step
            states = (
                checkpoint(execute, *args, use_reentrant=False)
                if use_gradient_checkpointing
                and self.training
                and (
                    getattr(self, "_gradient_checkpointing_layers", None) is None
                    or layer < self._gradient_checkpointing_layers
                )
                else execute(*args)
            )
            vs = copy.copy(vs)
            ls = copy.copy(ls)
            ast = copy.copy(ast)
            ls.payload = copy.copy(ls.payload)
            ast.payload = copy.copy(ast.payload)
            (vs.hidden_states, ls.payload.x_action, ast.payload.x_action) = states
        return (vb.finalize(vs), ab.extract_prediction(ast), lb.extract_prediction(ls))

    @torch.no_grad()
    def sample_preprocessed(
        self,
        inputs,
        steps=20,
        seed=42,
        active_action_mask=None,
        active_la_mask=None,
        action_shift=5.0,
        la_shift=5.0,
        video_shift=5.0,
    ):
        """Joint V/L/A sampling; caller supplies official inference preprocessing.
        Returns normalized actions and LA in the configured flow space.
        Never takes teacher labels.
        Independent-time LA2 uses each stream's own grid, time embedding and
        Euler increment. Equal configured schedules still have equal time values;
        inference does not independently randomize its integration times.
        """
        if steps < 1:
            raise ValueError("steps must be positive")
        if {"la_targets", "actions", "input_latents"} & set(inputs):
            raise ValueError("Future supervision is not an inference input")
        dev = self.device
        dt = self.dtype
        g = torch.Generator(device=dev).manual_seed(seed)
        inp = dict(inputs)
        b = inp["latents"].shape[0]
        a = torch.randn((b, 32, 80), device=dev, dtype=dt, generator=g)
        latent = torch.randn((b, *self.la_shape), device=dev, dtype=dt, generator=g)
        if active_la_mask is None:
            active_la_mask = getattr(self, "_v1_la_valid", None)
        if self.la_representation == "mapped_flow":
            lm = mapped_la_mask(active_la_mask, b, dev)
        elif self.la_representation in {"projected_tokens_mlp", "projected_frame_tokens_mlp"}:
            lm = projected_token_mask(active_la_mask, b, self.la_shape[1], dev, self.la_shape[0])
        else:
            lm = None if active_la_mask is None else active_la_mask.to(dev).bool().expand_as(latent)
        if lm is not None:
            latent.masked_fill_(~lm, 0)
            if self.la_representation == "native_frame_linear":
                inp["la_valid_steps"] = lm.any(dim=-1)
        sig = torch.linspace(1, 0, steps + 1, device=dev)
        sig = 5 * sig / (1 + 4 * sig)
        if self.la_representation in {"projected_frame_tokens_mlp", "native_frame_linear"} and self.independent_times:
            from lam_scaling.downstream.openwam.objectives.time_sampling import sigma_grid

            action_grid = sigma_grid(steps, action_shift, dev)
            la_grid = sigma_grid(steps, la_shift, dev)
            video_grid = sigma_grid(steps, video_shift, dev)
        else:
            if (action_shift, la_shift, video_shift) != (5.0, 5.0, 5.0):
                raise ValueError("Historical three-stream recipes preserve the shared shift5 grid")
            action_grid = la_grid = video_grid = sig
        inactive = (
            ~active_action_mask.to(dev).bool()
            if active_action_mask is not None
            else self._resolve_inactive_action_dims(None, dev)
        )
        pad_noise = a.clone()
        for i in range(steps):
            sa, sa_next = action_grid[i], action_grid[i + 1]
            sl, sl_next = la_grid[i], la_grid[i + 1]
            sv, sv_next = video_grid[i], video_grid[i + 1]
            at = (sa * 1000).expand(b).to(dt)
            lt = (sl * 1000).expand(b).to(dt)
            vt = (sv * 1000).expand(b).to(dt)
            (vp, ap, lp) = self(a, at, noisy_la=latent, la_timestep=lt, timestep=vt, **inp)
            inp["latents"] = inp["latents"] + (sv_next - sv) * vp
            if inp.get("first_frame_latents") is not None:
                inp["latents"][:, :, :1] = inp["first_frame_latents"]
            a = a + (sa_next - sa) * ap
            latent = latent + (sl_next - sl) * lp
            if lm is not None:
                latent.masked_fill_(~lm, 0)
            if inactive is not None:
                a[..., inactive] = sa_next * pad_noise[..., inactive]
        return dict(video_latents=inp["latents"], actions=a, latent_actions=latent)
