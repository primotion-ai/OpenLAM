"""DexJoCo-X joint sampling for the 82-coordinate policy."""

from wam_openlam.latent_action.faas82_la4096 import FAAS82WithLA
from wam_openlam.latent_action.sampling import NativeLASampling


class LAInferencePolicy(NativeLASampling, FAAS82WithLA):
    """Denoise video, controls and latent actions on one aligned schedule."""
