"""Joint sampling for the FAAS82 policy with a fixed-space LA auxiliary stream."""
from la_model import FAAS82WithLA
from openwam.model.latent_action.layout import ViewLayout
from openwam.model.latent_action.sampling import NativeLASampling


class LAInferencePolicy(NativeLASampling, FAAS82WithLA):
    pass


def install_for_evaluation(objective=None, hidden_dim=4096, layout=ViewLayout()):
    """Call before building/loading the FAAS82 model in a dedicated eval process."""
    import faas_model
    import la_model
    faas_model.install()
    la_model.install(hidden_dim=hidden_dim, layout=layout)
    from openwam.model.architectures.dual_system.joint_self_attn import DualSystemSelfAttnArchitecture
    if getattr(DualSystemSelfAttnArchitecture, "_la4096_eval_installed", False):
        return
    previous = DualSystemSelfAttnArchitecture.load_checkpoint
    def load(self, path, strict=True):
        from safetensors import safe_open
        with safe_open(path, framework="pt") as handle:
            la_model.check_linear_heads(handle, hidden_dim, layout)
        result = previous(self, path, strict)
        if not isinstance(self, FAAS82WithLA):
            raise ValueError("Expected a FAAS82 LA checkpoint")
        if objective is not None:
            self.la_objective = objective
        self.__class__ = LAInferencePolicy
        return result
    DualSystemSelfAttnArchitecture.load_checkpoint = load
    DualSystemSelfAttnArchitecture._la4096_eval_installed = True
