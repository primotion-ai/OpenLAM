"""OpenWAM training with one latent stream per camera."""

from .latent_action.layout import ViewLayout
from .latent_action.objective import LatentObjective


def configure_policy(model, layout: ViewLayout, *, mean, std):
    """Attach the latent expert before constructing the optimizer."""
    if hasattr(model, "la_backbone"):
        raise ValueError("The model already has a latent action expert")
    objective = LatentObjective("velocity", mean, std)
    if not objective.standardized or len(objective.mean) != layout.count:
        raise ValueError("Provide one training mean and standard deviation per camera")
    model.attach_la(weight=0.1, hidden_dim=4096, layout=layout)
    model.la_objective = objective
    return model


def train_step(model, optimizer, inputs, targets, valid):
    """Update one batch of OpenWAM inputs with frozen OpenLAM targets."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    result = model.compute_loss(la_targets=targets, la_valid=valid, **inputs)
    loss = result["loss"]
    loss.backward()
    optimizer.step()
    return {"loss": loss.detach(), "loss_la": result["loss_la"]}
