"""Recipe-bound prepared-input policies with explicit benchmark transforms."""

from pathlib import Path

from ..configuration import load_config
from ..inputs import activate_dependency, resolve_inputs


class PreparedPolicy:
    """Only current observations; the caller supplies audited preprocessing and action conversion."""

    def __init__(self, model, config, observation_encoder, action_transform, action_dim):
        if not callable(observation_encoder) or not callable(action_transform) or action_dim <= 0:
            raise ValueError(
                "Explicit benchmark transforms and environment action dimension required"
            )
        self.model, self.config = model, config
        self.encode, self.decode, self.action_dim = (
            observation_encoder,
            action_transform,
            action_dim,
        )
        self.reset()

    def reset(self):
        """Reset per-episode deterministic sampler seed; do not retain previous episode state."""
        self.calls = 0

    def infer(self, observation: dict) -> dict:
        """Return physical actions after the supplied inverse normalization/action mapping."""
        import torch

        from .sampling import sample

        if {"future_frames", "la_targets", "future_actions"} & set(observation):
            raise ValueError("Future supervision is not allowed in policy observations")
        inputs = self.encode(observation)
        with torch.inference_mode():
            result = sample(
                self.model, self.config, inputs, self.config.inference.seed + self.calls
            )
        actions = self.decode(result["actions"])
        if tuple(actions.shape) != (32, self.action_dim):
            raise ValueError(f"Environment actions must have shape (32,{self.action_dim})")
        if not torch.isfinite(torch.as_tensor(actions)).all():
            raise ValueError("Nonfinite environment action")
        self.calls += 1
        return {"actions": actions}


def load_policy(checkpoint: Path, identity: dict) -> PreparedPolicy:
    """Rebuild the declared foundation and strictly account for all trainable checkpoint keys."""
    from ..registration import build_model
    from ..runtime.checkpoint import load_model_state

    recipe_path = Path(identity["recipe"])
    config = resolve_inputs(load_config(recipe_path), recipe_path.resolve().parent)
    activate_dependency(config)
    import torch

    model = build_model(config, training=False)
    load_model_state(model, checkpoint)
    device = torch.device(identity.get("device", "cuda"))
    if hasattr(model, "set_dtype_device"):
        model.set_dtype_device(torch.bfloat16, device)
    else:
        model.to(device=device, dtype=torch.bfloat16)
    for module in model.modules():
        module.training = False
    return PreparedPolicy(
        model,
        config,
        identity["observation_encoder"],
        identity["action_transform"],
        identity["environment_action_dim"],
    )
