"""RoboCasa: left, wrist, right; shared LIBERO per-view P2 implementation."""
from omegaconf import OmegaConf

from openwam.model.latent_action.faas82_la4096 import NativeLAArchitecture
from openwam.model.latent_action.layout import ViewLayout
from openwam.model.latent_action.normalization import SCHEMA, validate
from openwam.model.latent_action.objective import LatentObjective
from openwam.model.latent_action.sampling import NativeLASampling

METHOD = "robocasa_per_view_p2_velocity"
CAMERAS = ("observation.images.robot0_agentview_left",
           "observation.images.robot0_eye_in_hand",
           "observation.images.robot0_agentview_right")
LAYOUT = ViewLayout(CAMERAS, separate_tokens=True, modality_causal=True)


def velocity_objective(la):
    if (ViewLayout.from_config(la) != LAYOUT or la.prediction_type != "velocity"
            or la.native_dim != LAYOUT.dim
            or la.tokens != 96 or la.steps != 32 or la.normalization != SCHEMA):
        raise ValueError("Invalid RoboCasa per-view P2 configuration")
    stats = validate(OmegaConf.to_container(la.stats, resolve=True), LAYOUT)
    return LatentObjective("velocity", stats["mean"], stats["std"])


class RoboCasaP2(NativeLAArchitecture):
    def compute_loss(self, *, la_valid, la_targets, **kwargs):
        if la_valid.shape != (*la_targets.shape[:2], 1):
            raise ValueError("Expected one transition validity flag per step")
        # All three physical cameras must be present. Tail padding has neither
        # camera availability nor supervision, as in the LIBERO adapter.
        mask = la_valid.bool().unsqueeze(-1).expand(-1, -1, LAYOUT.count, 2)
        return super().compute_loss(la_targets=la_targets, la_valid=mask, **kwargs)

    def attach(self, expert_dim):
        if self.action_backbone.action_dim != 80:
            raise ValueError("Expected unified 80-D actions")
        self.attach_la(hidden_dim=expert_dim, layout=LAYOUT)


class RoboCasaP2Inference(NativeLASampling, RoboCasaP2):
    def generate(self, schedule, prompt, *, camera_mask=(True, True, True), **kwargs):
        return super().generate(schedule, prompt, camera_mask=camera_mask, **kwargs)
