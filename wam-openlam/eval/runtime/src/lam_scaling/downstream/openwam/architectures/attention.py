"""Stream visibility; True permits a query to read a key."""

import torch


def joint_mask(video, video_length, action_length, la_length, tokens_per_frame, device, preset, la_valid_steps=None):
    """Preserve native video masking and protect observed-video queries."""
    v, latent = video_length, la_length
    mask = torch.ones(
        v + latent + action_length, v + latent + action_length, dtype=torch.bool, device=device
    )
    mask[:v, :v] = video.build_video_to_video_mask(
        video_seq_len=v, video_tokens_per_frame=tokens_per_frame, device=device
    )
    mask[:tokens_per_frame, v:] = False
    if preset in {"oneway", "action_video_feedback"}:
        mask[:v, v : v + latent] = False
        mask[v : v + latent, v + latent :] = False
        if preset == "oneway":
            mask[:v, v + latent :] = False
    elif preset != "mutual":
        raise ValueError(f"Unknown three-stream mask: {preset}")
    if la_valid_steps is not None:
        if la_valid_steps.ndim != 2 or la_valid_steps.shape[1] != latent:
            raise ValueError("Expected a per-sample [B, LA steps] mask")
        keys = torch.ones((len(la_valid_steps), len(mask)), dtype=torch.bool, device=device)
        keys[:, v:v+latent] = la_valid_steps
        return mask[None, None] & keys[:, None, None, :]
    return mask


def attention_mask(device, preset="oneway"):
    """LA then Action; preserve chunk-wise self-attention, not causal time attention."""
    mask = torch.ones(64, 64, dtype=torch.bool, device=device)
    if preset == "oneway":
        mask[:32, 32:] = False
    elif preset != "bidirectional":
        raise ValueError(f"Unknown two-stream mask: {preset}")
    return mask
