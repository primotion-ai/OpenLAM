"""Two-view native-velocity policy for the LIBERO clean-50k cache."""
from omegaconf import OmegaConf

from .faas82_la4096 import NativeLAArchitecture
from .layout import ViewLayout
from .normalization import SCHEMA, validate
from .objective import LatentObjective
from .sampling import NativeLASampling

METHOD = "libero_per_view_p2_velocity"
LAYOUT = ViewLayout(("observation.images.image", "observation.images.wrist_image"),
                    separate_tokens=True, modality_causal=True)
WIDTH = 4096


def velocity_objective(la):
    if (ViewLayout.from_config(la) != LAYOUT or la.prediction_type != "velocity"
            or la.expert_dim != WIDTH or la.native_dim != LAYOUT.dim or la.tokens != 64
            or la.normalization != SCHEMA):
        raise ValueError("Invalid LIBERO per-view velocity configuration")
    stats = validate(OmegaConf.to_container(la.stats, resolve=True), la.data_identity.labels, LAYOUT)
    return LatentObjective("velocity", stats["mean"], stats["std"])


class LiberoP2(NativeLAArchitecture):
    def compute_loss(self, *, la_valid, la_targets, **kwargs):
        # Both cameras have a teacher receipt for each physical transition.
        # LIBERO's old window reader reports one shared flag for a padded tail.
        if la_valid.shape != (*la_targets.shape[:2], 1):
            raise ValueError("Expected one LIBERO transition validity flag per step")
        view_mask = la_valid.bool().unsqueeze(-1).expand(-1, -1, LAYOUT.count, 2)
        return super().compute_loss(la_targets=la_targets, la_valid=view_mask, **kwargs)

    def attach(self, expert_dim):
        if self.action_backbone.action_dim != 80 or expert_dim != WIDTH:
            raise ValueError("Expected LIBERO unified 80-D actions and a 4096-wide LA expert")
        self.attach_la(hidden_dim=expert_dim, layout=LAYOUT)


class LiberoP2Inference(NativeLASampling, LiberoP2):
    def generate(self, schedule, prompt, *, camera_mask=(True, True), **kwargs):
        return super().generate(schedule, prompt, camera_mask=camera_mask, **kwargs)
