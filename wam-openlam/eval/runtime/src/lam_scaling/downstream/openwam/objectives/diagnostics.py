"""Mask counts in each native reduction's units; diagnostics do not alter the loss."""

import torch

from ..components.latent_action import mapped_la_mask, projected_token_mask


def mask_statistics(model, config, inputs: dict) -> dict:
    """Report batch means before and after denominator clamping (video units are frames)."""
    counts = {}
    actions = inputs["actions"]
    batch = actions.shape[0]
    pad = inputs.get("action_is_pad")
    if pad is None:
        counts["action"] = torch.full(
            (batch,), actions.shape[1] * actions.shape[2], device=actions.device
        )
    else:
        valid = ~pad.bool()
        if valid.ndim == 3 and valid.shape != actions.shape:
            valid = valid.any(-1)
        counts["action"] = valid.reshape(batch, -1).sum(-1)
    if config.model.architecture in {"native_video_action", "video_la_action"}:
        counts["video"] = (~inputs["video_is_pad"].bool()).sum(-1)
    if config.teacher is not None:
        target = inputs["la_targets"]
        valid = inputs.get("la_valid")
        if config.model.representation == "mapped_flow":
            valid = mapped_la_mask(valid, batch, target.device)
            if valid is None:
                valid = torch.ones(batch, 32, 80, dtype=torch.bool, device=target.device)
        elif config.model.representation in {"projected_tokens_mlp", "projected_frame_tokens_mlp"}:
            tokens, width = model.la_shape
            valid = projected_token_mask(valid, batch, width, target.device, tokens)
            if valid is None:
                valid = torch.ones(batch, tokens, width, dtype=torch.bool, device=target.device)
        else:
            valid = (
                torch.ones_like(target, dtype=torch.bool)
                if valid is None
                else valid.bool().expand_as(target)
            )
            if hasattr(model, "_la_valid"):
                valid = valid & model._la_valid
        counts["la"] = valid.reshape(batch, -1).sum(-1)
    return {
        key: value
        for stream, count in counts.items()
        for key, value in (
            (f"valid/{stream}/count_mean", count.float().mean()),
            (f"valid/{stream}/denominator_mean", count.clamp_min(1).float().mean()),
        )
    }
