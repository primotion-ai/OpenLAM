"""Build the DexJoCo-X policy with the selected checkpoint's LA settings."""
from pathlib import Path

from omegaconf import OmegaConf
from faas_model import install
from la_inference import LAInferencePolicy
from openwam.model.latent_action.layout import ViewLayout
from policy_config import checkpoint_objective


def checkpoint_factory(checkpoint):
    cfg = OmegaConf.load(Path(checkpoint).parent / 'config.yaml')
    layout = ViewLayout.from_config(cfg.la)
    objective = checkpoint_objective(cfg)
    install()

    def build(params):
        model = LAInferencePolicy(cfg=params)
        model.attach_la(cfg.la.get('loss_weight', 0.1), cfg.la.hidden_dim, layout)
        model.la_objective = objective
        return model

    return build
