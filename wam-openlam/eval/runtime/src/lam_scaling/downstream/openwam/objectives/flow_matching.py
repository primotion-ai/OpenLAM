"""Historical flow objectives; only cached teacher tensors are detached."""

import torch
from torch.nn import functional as F

from lam_scaling.downstream.openwam.components.latent_action import (
    mapped_la_mask,
    projected_token_mask,
)


def raw_stream_loss(
    self,
    *,
    actions,
    la_targets,
    la_valid=None,
    lambda_video=1.0,
    lambda_action=1.0,
    lambda_la=1.0,
    **inputs,
):
    """Token flow loss; LA1 projects detached raw targets before drawing noise.

    The LA1 projector remains differentiable through both the noised input and
    velocity target. LA0 and historical raw-slot objectives keep raw coordinates.
    """
    vb = self.video_backbone
    sched = self.action_backbone.scheduler
    dev = self.device
    dtype = self.dtype
    b = actions.shape[0]
    max_tb = int(inputs.pop("max_timestep_boundary", 1) * len(vb.scheduler.timesteps))
    min_tb = int(inputs.pop("min_timestep_boundary", 0) * len(vb.scheduler.timesteps))
    vi = torch.randint(min_tb, max_tb, (b,))
    ai = torch.randint(0, len(sched.timesteps), (b,))
    li = torch.randint(0, len(sched.timesteps), (b,)) if self.independent_times else ai
    vt = vb.scheduler.timesteps[vi].to(dev, dtype)
    at = sched.timesteps[ai].to(dev, dtype)
    lt = sched.timesteps[li].to(dev, dtype)
    vs = vb.scheduler.sigmas[vi].to(dev, dtype).view(b, 1, 1, 1, 1)
    ass = sched.sigmas[ai].to(dev, dtype).view(b, 1, 1)
    lss = sched.sigmas[li].to(dev, dtype).view(b, 1, 1)
    clean = inputs["input_latents"]
    vn = torch.randn_like(clean)
    inputs["latents"] = (1 - vs) * clean + vs * vn
    if inputs.get("first_frame_latents") is not None:
        inputs["latents"][:, :, :1] = inputs["first_frame_latents"]
    actions = actions.to(dev, dtype)
    la_targets = la_targets.detach().to(dev, dtype)
    if la_valid is None:
        la_valid = getattr(self, "_v1_la_valid", None)
    valid_la = None if la_valid is None else la_valid.to(dev).bool().expand_as(la_targets)
    if valid_la is not None:
        la_targets = la_targets.masked_fill(~valid_la, 0)
    if self.la_representation in {"projected_tokens_mlp", "projected_frame_tokens_mlp"}:
        la_targets = self.la_backbone.target_projector(la_targets)
        valid_la = projected_token_mask(la_valid, b, la_targets.shape[-1], dev, la_targets.shape[1])
        if valid_la is not None:
            la_targets = la_targets.masked_fill(~valid_la, 0)
        la_valid = valid_la
    an = torch.randn_like(actions)
    ln = torch.randn_like(la_targets)
    if valid_la is not None:
        ln = ln.masked_fill(~valid_la, 0)
    na = sched.add_noise(actions, an, ass)
    nl = sched.add_noise(la_targets, ln, lss)
    kw = dict(inputs)
    if self.la_representation == "native_frame_linear" and valid_la is not None:
        kw["la_valid_steps"] = valid_la.any(dim=-1)
    prop = kw.pop("proprio", None)
    pm = kw.pop("proprio_mask", None)
    ck = kw.pop("use_gradient_checkpointing", False)
    off = kw.pop("use_gradient_checkpointing_offload", False)
    kw.pop("action_is_pad", None)
    kw.pop("video_is_pad", None)
    if pm is not None:
        kw["_proprio_sample_mask"] = pm
    (vp, ap, lp) = self(
        na,
        at,
        noisy_la=nl,
        la_timestep=lt,
        proprio=prop,
        timestep=vt,
        use_gradient_checkpointing=ck,
        use_gradient_checkpointing_offload=off,
        **kw,
    )
    lv = self._compute_video_loss(vp, vn - clean, vi, inputs, dev)
    la = self._compute_action_loss(ap, sched.training_target(actions, an), ai, sched, inputs, dev)
    if valid_la is not None:
        lp = lp.masked_fill(~valid_la, 0)
    err = (lp.float() - sched.training_target(la_targets, ln).float()).square()
    valid = torch.ones_like(err) if la_valid is None else la_valid.to(dev).expand_as(err).float()
    per = (err * valid).sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)
    weights = (
        sched.training_weight(li).to(dev)
        if hasattr(sched, "training_weight")
        else torch.ones_like(per)
    )
    ll = (per * weights.reshape(-1)).mean()
    return dict(
        loss=lambda_video * lv + lambda_action * la + lambda_la * ll,
        loss_video=lv.detach(),
        loss_action=la.detach(),
        loss_la=ll.detach(),
    )


def mapped_stream_loss(
    self,
    *,
    actions,
    la_targets,
    la_valid=None,
    lambda_video=1.0,
    lambda_action=1.0,
    lambda_la=1.0,
    **inputs,
):
    vb = self.video_backbone
    sched = self.action_backbone.scheduler
    dev = self.device
    dtype = self.dtype
    b = actions.shape[0]
    max_tb = int(inputs.pop("max_timestep_boundary", 1) * len(vb.scheduler.timesteps))
    min_tb = int(inputs.pop("min_timestep_boundary", 0) * len(vb.scheduler.timesteps))
    vi = torch.randint(min_tb, max_tb, (b,))
    ai = torch.randint(0, len(sched.timesteps), (b,))
    vt = vb.scheduler.timesteps[vi].to(dev, dtype)
    at = sched.timesteps[ai].to(dev, dtype)
    vs = vb.scheduler.sigmas[vi].to(dev, dtype).view(b, 1, 1, 1, 1)
    ass = sched.sigmas[ai].to(dev, dtype).view(b, 1, 1)
    clean = inputs["input_latents"]
    vn = torch.randn_like(clean)
    inputs["latents"] = (1 - vs) * clean + vs * vn
    if inputs.get("first_frame_latents") is not None:
        inputs["latents"][:, :, :1] = inputs["first_frame_latents"]
    actions = actions.to(dev, dtype)
    la_targets = la_targets.detach().to(dev, dtype)
    if la_targets.shape[1:] == (8, 3, 7, 128):
        la_targets = la_targets.reshape(b, 8, 2688)
    if la_targets.shape[1:] != (8, 2688):
        raise ValueError(f"Raw LA target shape: {la_targets.shape}")
    if la_valid is None:
        la_valid = getattr(self, "_v1_la_valid", None)
    if la_valid is not None:
        raw_mask = la_valid.to(dev).bool()
        if raw_mask.ndim == 5:
            raw_mask = raw_mask.reshape(raw_mask.shape[0], 8, 2688)
        la_targets = la_targets.masked_fill(~raw_mask.expand_as(la_targets), 0)
    valid_la = mapped_la_mask(la_valid, b, dev)
    la_targets = self.la_backbone.target_projector(la_targets)
    if valid_la is not None:
        la_targets = la_targets.masked_fill(~valid_la, 0)
    an = torch.randn_like(actions)
    ln = torch.randn_like(la_targets)
    if valid_la is not None:
        ln = ln.masked_fill(~valid_la, 0)
    na = sched.add_noise(actions, an, ass)
    nl = sched.add_noise(la_targets, ln, ass)
    kw = dict(inputs)
    prop = kw.pop("proprio", None)
    pm = kw.pop("proprio_mask", None)
    ck = kw.pop("use_gradient_checkpointing", False)
    off = kw.pop("use_gradient_checkpointing_offload", False)
    kw.pop("action_is_pad", None)
    kw.pop("video_is_pad", None)
    if pm is not None:
        kw["_proprio_sample_mask"] = pm
    (vp, ap, lp) = self(
        na,
        at,
        noisy_la=nl,
        la_timestep=at,
        proprio=prop,
        timestep=vt,
        use_gradient_checkpointing=ck,
        use_gradient_checkpointing_offload=off,
        **kw,
    )
    lv = self._compute_video_loss(vp, vn - clean, vi, inputs, dev)
    la = self._compute_action_loss(ap, sched.training_target(actions, an), ai, sched, inputs, dev)
    if valid_la is not None:
        lp = lp.masked_fill(~valid_la, 0)
    err = (lp.float() - sched.training_target(la_targets, ln).float()).square()
    valid = torch.ones_like(err) if valid_la is None else valid_la.float()
    per = (err * valid).sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)
    weights = (
        sched.training_weight(ai).to(dev)
        if hasattr(sched, "training_weight")
        else torch.ones_like(per)
    )
    ll = (per * weights.reshape(-1)).mean()
    return dict(
        loss=lambda_video * lv + lambda_action * la + lambda_la * ll,
        loss_video=lv.detach(),
        loss_action=la.detach(),
        loss_la=ll.detach(),
    )


def control_loss(
    self,
    *,
    actions,
    la_targets,
    context,
    proprio=None,
    proprio_mask=None,
    context_mask=None,
    seq_lens=None,
    action_is_pad=None,
    la_valid=None,
    use_gradient_checkpointing=True,
    lambda_action=1.0,
    lambda_la=1.0,
):
    sched = self.action_backbone.scheduler
    (b, dev, dtype) = (actions.shape[0], self.device, self.dtype)
    ai = torch.randint(0, len(sched.timesteps), (b,))
    at = sched.timesteps[ai].to(dev, dtype)
    sigma = sched.sigmas[ai].to(dev, dtype).view(b, 1, 1)
    actions = actions.to(dev, dtype)
    valid = self._la_valid.expand(b, -1, -1)
    if la_valid is not None:
        valid = valid & la_valid.to(dev).bool().expand_as(valid)
    target = la_targets.detach().to(dev, dtype).masked_fill(~valid, 0)
    an = torch.randn_like(actions)
    ln = torch.randn_like(target).masked_fill(~valid, 0)
    (ap, lp) = self(
        sched.add_noise(actions, an, sigma),
        at,
        noisy_la=sched.add_noise(target, ln, sigma),
        context=context,
        proprio=proprio,
        proprio_mask=proprio_mask,
        context_mask=context_mask,
        seq_lens=seq_lens,
        use_gradient_checkpointing=use_gradient_checkpointing,
    )
    al = self._compute_action_loss(
        ap, sched.training_target(actions, an), ai, sched, {"action_is_pad": action_is_pad}, dev
    )
    err = F.mse_loss(lp.float(), sched.training_target(target, ln).float(), reduction="none")
    per_sample = (err * valid).sum((1, 2)) / valid.sum((1, 2)).clamp(min=1)
    ll = (per_sample * sched.training_weight(ai).to(dev, torch.float32)).mean()
    return dict(
        loss=lambda_action * al + lambda_la * ll, loss_action=al.detach(), loss_la=ll.detach()
    )


def separate_obs_loss(
    self,
    *,
    actions,
    la_targets,
    context,
    obs_latents,
    proprio=None,
    proprio_mask=None,
    context_mask=None,
    seq_lens=None,
    action_is_pad=None,
    la_valid=None,
    use_gradient_checkpointing=True,
    lambda_action=1.0,
    lambda_la=1.0,
):
    sched = self.action_backbone.scheduler
    (b, dev, dtype) = (actions.shape[0], self.device, self.dtype)
    ai = torch.randint(0, len(sched.timesteps), (b,))
    at = sched.timesteps[ai].to(dev, dtype)
    sigma = sched.sigmas[ai].to(dev, dtype).view(b, 1, 1)
    actions = actions.to(dev, dtype)
    valid = self._la_valid.expand(b, -1, -1)
    if la_valid is not None:
        valid = valid & la_valid.to(dev).bool().expand_as(valid)
    target = la_targets.detach().to(dev, dtype).masked_fill(~valid, 0)
    an = torch.randn_like(actions)
    ln = torch.randn_like(target).masked_fill(~valid, 0)
    (ap, lp) = self(
        sched.add_noise(actions, an, sigma),
        at,
        noisy_la=sched.add_noise(target, ln, sigma),
        context=context,
        obs_latents=obs_latents,
        proprio=proprio,
        proprio_mask=proprio_mask,
        context_mask=context_mask,
        seq_lens=seq_lens,
        use_gradient_checkpointing=use_gradient_checkpointing,
    )
    al = self._compute_action_loss(
        ap, sched.training_target(actions, an), ai, sched, {"action_is_pad": action_is_pad}, dev
    )
    err = F.mse_loss(lp.float(), sched.training_target(target, ln).float(), reduction="none")
    per_sample = (err * valid).sum((1, 2)) / valid.sum((1, 2)).clamp(min=1)
    ll = (per_sample * sched.training_weight(ai).to(dev, torch.float32)).mean()
    return dict(
        loss=lambda_action * al + lambda_la * ll, loss_action=al.detach(), loss_la=ll.detach()
    )


def unified_obs_loss(
    self,
    *,
    actions,
    la_targets,
    context,
    obs_latents,
    proprio=None,
    proprio_mask=None,
    context_mask=None,
    seq_lens=None,
    action_is_pad=None,
    la_valid=None,
    use_gradient_checkpointing=True,
    lambda_action=1.0,
    lambda_la=1.0,
):
    sched = self.action_backbone.scheduler
    la_sched = self.la_backbone.scheduler
    (b, dev, dtype) = (actions.shape[0], self.device, self.dtype)
    ai = torch.randint(0, len(sched.timesteps), (b,))
    li = torch.randint(0, len(la_sched.timesteps), (b,))
    at = sched.timesteps[ai].to(dev, dtype)
    lt = la_sched.timesteps[li].to(dev, dtype)
    sigma = sched.sigmas[ai].to(dev, dtype).view(b, 1, 1)
    la_sigma = la_sched.sigmas[li].to(dev, dtype).view(b, 1, 1)
    actions = actions.to(dev, dtype)
    valid = self._la_valid.expand(b, -1, -1)
    if la_valid is not None:
        valid = valid & la_valid.to(dev).bool().expand_as(valid)
    target = la_targets.detach().to(dev, dtype).masked_fill(~valid, 0)
    an = torch.randn_like(actions)
    ln = torch.randn_like(target).masked_fill(~valid, 0)
    (ap, lp) = self(
        sched.add_noise(actions, an, sigma),
        at,
        noisy_la=la_sched.add_noise(target, ln, la_sigma),
        la_timestep=lt,
        context=context,
        obs_latents=obs_latents,
        proprio=proprio,
        proprio_mask=proprio_mask,
        context_mask=context_mask,
        seq_lens=seq_lens,
        use_gradient_checkpointing=use_gradient_checkpointing,
    )
    al = self._compute_action_loss(
        ap, sched.training_target(actions, an), ai, sched, {"action_is_pad": action_is_pad}, dev
    )
    err = F.mse_loss(lp.float(), la_sched.training_target(target, ln).float(), reduction="none")
    per_sample = (err * valid).sum((1, 2)) / valid.sum((1, 2)).clamp(min=1)
    ll = (per_sample * la_sched.training_weight(li).to(dev, torch.float32)).mean()
    return dict(
        loss=lambda_action * al + lambda_la * ll, loss_action=al.detach(), loss_la=ll.detach()
    )
