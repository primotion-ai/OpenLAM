"""Construct the LA objective from the training configuration."""
from omegaconf import OmegaConf

from openwam.model.latent_action.layout import ViewLayout
from openwam.model.latent_action.normalization import validate
from openwam.model.latent_action.objective import LatentObjective


def checkpoint_objective(cfg):
    target = cfg.la.get("prediction_type", "velocity")
    if cfg.la.get("normalization", "none") == "none":
        return LatentObjective(target)
    record = OmegaConf.select(cfg, "provenance.la_normalization")
    if record is None:
        raise ValueError("Checkpoint is missing fitted LA statistics")
    stats = validate(OmegaConf.to_container(record, resolve=True), ViewLayout.from_config(cfg.la))
    return LatentObjective(target, stats["mean"], stats["std"])
