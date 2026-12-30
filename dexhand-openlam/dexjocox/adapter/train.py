"""Three-camera OpenWAM adaptation for the 82-coordinate hand action space."""

from wam_openlam.latent_action.layout import ViewLayout
from wam_openlam.train import configure_policy, train_step

LAYOUT = ViewLayout(separate_tokens=True, modality_causal=True)


def configure_hand_policy(model, *, mean, std):
    """Configure an FAAS82WithLA model before building the optimizer."""
    if model.action_backbone.action_dim != 82:
        raise ValueError("DexJoCo-X requires 82 action coordinates")
    return configure_policy(model, LAYOUT, mean=mean, std=std)


def train_batch(model, optimizer, inputs, targets, valid):
    """Use the joint mask in inputs and the camera mask in valid."""
    if targets.shape[1:] != (32, LAYOUT.dim) or valid.shape != (len(targets), 32, 3, 2):
        raise ValueError("Expected 32 transitions with front and two wrist views")
    return train_step(model, optimizer, inputs, targets, valid)
