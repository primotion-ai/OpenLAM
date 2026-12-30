"""Batch current inputs separately from masked supervised targets."""

import torch


def collate_cached(samples, context_padding_multiple=1):
    """Pad only masked context positions; never truncate tokens or alter valid values."""
    result = {k: torch.stack([x[k] for x in samples]) for k in samples[0] if k != "context"}
    lens = torch.tensor([len(x["context"]) for x in samples])
    length = int(lens.max())
    if context_padding_multiple < 1:
        raise ValueError("Context padding multiple must be positive")
    length = ((length + context_padding_multiple - 1) // context_padding_multiple) * context_padding_multiple
    ctx = torch.zeros(len(samples), length, 4096, dtype=torch.bfloat16)
    for i, x in enumerate(samples):
        ctx[i, : len(x["context"])] = x["context"]
    result.update(
        context=ctx, seq_lens=lens, context_mask=torch.arange(length)[None] < lens[:, None]
    )
    return result


def training_inputs(batch, device, architecture, *, use_gradient_checkpointing=True):
    """Move only fields consumed by the selected architecture; preserve supplied masks."""
    values = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
    if architecture in {"native_video_action", "video_la_action"}:
        b = values["actions"].shape[0]
        values.setdefault("video_is_pad", torch.zeros(b, 2, dtype=torch.bool, device=device))
        values.update(
            first_frame_latents=values["input_latents"][:, :, :1].clone(),
            fuse_vae_embedding_in_latents=True,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=False,
            num_clean_prefix_frames=0,
            height=384,
            width=320,
            num_frames=9,
        )
    else:
        allowed = {
            "actions",
            "action_is_pad",
            "proprio",
            "proprio_mask",
            "context",
            "context_mask",
            "seq_lens",
            "la_targets",
            "la_valid",
        }
        if architecture == "obs_la_action":
            allowed.add("obs_latents")
            if values["obs_latents"].shape[1:] != (48, 1, 24, 20):
                raise ValueError("Only current observation permitted")
        if set(values) - allowed:
            raise ValueError(f"Unexpected batch keys: {set(values) - allowed}")
        values["use_gradient_checkpointing"] = use_gradient_checkpointing
    return values
