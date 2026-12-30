"""Modality-causal attention with the LIBERO per-view latent action heads."""

from openwam.model.architectures.dual_system.mot_driver import DualSystemMoTDriver
from openwam.model.latent_action.faas82_la4096 import NativeLAArchitecture
from openwam.model.latent_action.layout import ViewLayout
from openwam.model.latent_action.normalization import SCHEMA, validate
from openwam.model.latent_action.objective import LatentObjective
from openwam.model.latent_action.sampling import NativeLASampling

from contract import CAMERAS

LAYOUT = ViewLayout(CAMERAS, separate_tokens=True, modality_causal=True)
WIDTH = 4096


def velocity_objective(la):
    if (la.attention_mode != "modality_causal" or ViewLayout.from_config(la) != LAYOUT or la.prediction_type != "velocity"
            or la.expert_dim != WIDTH or la.native_dim != 21504 or la.tokens != 96
            or la.normalization != SCHEMA):
        raise ValueError("Invalid VLABench three-view P2 causal attention configuration")
    from omegaconf import OmegaConf

    stats = validate(OmegaConf.to_container(la.stats, resolve=True), la.data_identity.labels, LAYOUT)
    return LatentObjective("velocity", stats["mean"], stats["std"])


class VLABenchP2(NativeLAArchitecture):
    def compute_loss(self, *, la_valid, la_targets, **kwargs):
        # LIBERO-Plus emits one physical-transition bit per step. Expand the
        # same bit over the ordered VLABench views and both native mask fields.
        if la_valid.shape != (*la_targets.shape[:2], 1):
            raise ValueError("Expected one VLABench transition flag per step")
        view_mask = la_valid.bool().unsqueeze(-1).expand(-1, -1, LAYOUT.count, 2)
        return super().compute_loss(la_targets=la_targets, la_valid=view_mask, **kwargs)

    def attach(self, expert_dim):
        if self.action_backbone.action_dim != 80 or expert_dim != WIDTH:
            raise ValueError("Expected unified 80-D actions and a 4096-wide LA expert")
        self.attach_la(hidden_dim=expert_dim, layout=LAYOUT)


class VLABenchP2Inference(NativeLASampling, VLABenchP2):
    def generate(self, schedule, prompt, *, camera_mask=(True, True, True), **kwargs):
        return super().generate(schedule, prompt, camera_mask=camera_mask, **kwargs)
