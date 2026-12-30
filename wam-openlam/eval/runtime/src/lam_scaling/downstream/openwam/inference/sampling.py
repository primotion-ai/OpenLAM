"""Explicit prepared-input sampling; no training targets or teacher dependencies."""


def sample(model, config, inputs, seed):
    """Select by architecture capabilities, never by an OW experiment number."""
    import torch

    from ..objectives.time_sampling import sigma_grid

    arch = config.model.architecture
    if {"actions", "la_targets", "la_valid", "input_latents"} & set(inputs):
        raise ValueError("Future targets are not policy observations")
    if arch != "native_video_action":
        kw = {"steps": config.inference.steps, "seed": seed}
        if config.model.conditioning == "unified_context":
            kw.update(
                action_shift=config.inference.action_shift, la_shift=config.inference.la_shift
            )
        elif (
            config.model.representation in {"projected_frame_tokens_mlp", "native_frame_linear"}
            and config.model.independent_times
        ):
            kw.update(
                action_shift=config.inference.action_shift,
                la_shift=config.inference.la_shift,
                video_shift=config.inference.video_shift,
            )
        return model.sample_preprocessed(inputs, **kw)
    device, dtype = model.device, model.dtype
    batch = inputs["latents"].shape[0]
    gen = torch.Generator(device=device).manual_seed(seed)
    actions = torch.randn(batch, 32, 80, device=device, dtype=dtype, generator=gen)
    initial = actions.clone()
    kw = dict(inputs)
    grid = sigma_grid(config.inference.steps, config.inference.action_shift, device)
    inactive = model._resolve_inactive_action_dims(None, device)
    with torch.no_grad():
        for sigma, next_sigma in zip(grid[:-1], grid[1:]):
            t = (sigma * 1000).expand(batch).to(dtype)
            video, action = model(actions, t, timestep=t, **kw)
            kw["latents"] = kw["latents"] + (next_sigma - sigma) * video
            if kw.get("first_frame_latents") is not None:
                kw["latents"][:, :, :1] = kw["first_frame_latents"]
            actions = actions + (next_sigma - sigma) * action
            if inactive is not None:
                actions[..., inactive] = next_sigma * initial[..., inactive]
    return {"actions": actions, "video_latents": kw["latents"]}
