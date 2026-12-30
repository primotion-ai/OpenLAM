"""Explicit factories. Recipe family numbers do not control implementation."""

from .inputs import activate_dependency

CAPABILITIES = {
    "configuration": "implemented",
    "legacy_cached_data": "implemented",
    "training": "cached_zero2_requires_gpu_acceptance",
    "policy_preprocessed": "implemented_requires_weight_acceptance",
    "rgb_rollout": "not_implemented",
    "legacy_full_state_cross_backend": "unsupported",
}


def build_model(config, *, training=True):
    """Construct foundation normally, then add the declared independent components."""
    activate_dependency(config)
    import gc

    import torch
    from openwam.train.utils.ckpt_model_loader import build_architecture_from_ckpt_dir

    model_config = config.model
    factory = None
    if model_config.architecture == "video_la_action":
        from .architectures.video_la_action import VideoLAAction

        def factory(params):
            return VideoLAAction(cfg=params)

    _, foundation, cfg = build_architecture_from_ckpt_dir(
        config.assets.foundation, weights_required=True, architecture_factory=factory
    )
    foundation.set_dtype_device(torch.bfloat16, torch.device("cpu"))
    foundation.freeze_modules(list(cfg.model.freeze))
    if model_config.architecture == "video_la_action":
        foundation.configure_method(model_config)
        model = foundation
    elif model_config.architecture == "native_video_action":
        model = foundation
    else:
        from .components.latent_action import make_la

        la = make_la(foundation.action_backbone)
        if model_config.architecture == "la_action_control":
            from .architectures.la_action_control import LAActionControl

            cls = LAActionControl
        else:
            from .architectures.obs_la_action import SeparateObsLAAction, UnifiedObsLAAction

            cls = (
                SeparateObsLAAction
                if model_config.conditioning == "separate_visual"
                else UnifiedObsLAAction
            )
        model = cls(
            foundation.action_backbone,
            la,
            foundation.proprio_encoder,
            valid_la_dims=model_config.valid_la_dims,
        )
        model.attention_preset = model_config.attention
        del foundation
        gc.collect()
    if training and hasattr(model, "video_backbone"):
        for name in ("vae", "text_encoder", "video_encoder", "image_encoder"):
            if hasattr(model.video_backbone, name):
                setattr(model.video_backbone, name, None)
    model.init_training_schedulers(1000)
    if hasattr(model, "set_training_runtime"):
        model.set_training_runtime(
            use_gradient_checkpointing=config.runtime.gradient_checkpointing_layers != 0,
            use_gradient_checkpointing_offload=False,
            gradient_checkpointing_layers=config.runtime.gradient_checkpointing_layers,
        )
    return model
