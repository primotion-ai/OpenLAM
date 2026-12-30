"""Three-view native-velocity policy for the RoboTwin clean-50k cache."""
from omegaconf import OmegaConf

from openwam.model.latent_action.faas82_la4096 import NativeLAArchitecture
from openwam.model.latent_action.layout import ViewLayout
from openwam.model.latent_action.normalization import SCHEMA, validate
from openwam.model.latent_action.objective import LatentObjective
from openwam.model.latent_action.sampling import NativeLASampling

METHOD = "robotwin_per_view_p2_velocity"
LAYOUT = ViewLayout(("cam_head", "cam_left_wrist", "cam_right_wrist"),
                    separate_tokens=True, modality_causal=True)
WIDTH = 4096


def velocity_objective(la):
    if (ViewLayout.from_config(la) != LAYOUT or la.prediction_type != "velocity"
            or la.expert_dim != WIDTH or la.native_dim != LAYOUT.dim or la.tokens != 96 or la.steps != 32
            or la.normalization != SCHEMA):
        raise ValueError("Invalid RoboTwin per-view velocity configuration")
    stats = validate(OmegaConf.to_container(la.stats, resolve=True), la.data_identity.labels, LAYOUT)
    return LatentObjective("velocity", stats["mean"], stats["std"])


class RoboTwinP2(NativeLAArchitecture):
    def compute_loss(self, *, la_valid, la_targets, **kwargs):
        # The cache reader loads all three arrays for every real transition.
        # Its time mask therefore applies to availability and supervision in all views.
        if la_valid.shape != (*la_targets.shape[:2], 1):
            raise ValueError("Expected one RoboTwin transition validity flag per step")
        view_mask = la_valid.bool().unsqueeze(-1).expand(-1, -1, LAYOUT.count, 2)
        return super().compute_loss(la_targets=la_targets, la_valid=view_mask, **kwargs)

    def attach(self, expert_dim):
        if self.action_backbone.action_dim != 80 or expert_dim != WIDTH:
            raise ValueError("Expected RoboTwin unified 80-D actions and a 4096-wide LA expert")
        self.attach_la(hidden_dim=expert_dim, layout=LAYOUT)


class RoboTwinP2Inference(NativeLASampling, RoboTwinP2):
    def generate(self, schedule, prompt, *, camera_mask=(True, True, True), **kwargs):
        return super().generate(schedule, prompt, camera_mask=camera_mask, **kwargs)
