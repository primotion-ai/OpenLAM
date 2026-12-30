"""Joint sampling for the FAAS82 policy with a fixed-space LA auxiliary stream."""
from la_model import FAAS82WithLA
from openwam.model.latent_action.sampling import NativeLASampling


class LAInferencePolicy(NativeLASampling, FAAS82WithLA):
    pass
