"""Refuse cross-experiment optimizer restores before torchrun."""
import sys
from pathlib import Path
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


def check_resume(folder, current):
    saved = OmegaConf.load(Path(folder) / "config.yaml")
    for section in ("downstream", "la", "teacher", "dataloader", "training", "project.seed"):
        old = OmegaConf.select(saved, section)
        new = OmegaConf.select(current, section)
        if section == "la" and old is not None and new is not None and "cameras" in new:
            from openwam.model.latent_action.layout import ViewLayout
            old, new = (OmegaConf.to_container(v, resolve=True) for v in (old, new))
            for record in (old, new):
                dim = ViewLayout(record["cameras"]).dim
                for key in ("concat_input_dim", "noise_space_dim"):
                    if record.pop(key, dim) != dim:
                        raise SystemExit(f"Resume rejected: {key} disagrees with camera layout")
        if section == "downstream" and old is not None and new is not None:
            # The preset label is metadata. Compare the actual settings.
            old, new = (OmegaConf.to_container(v, resolve=True) for v in (old, new))
            for record in (old, new):
                record.pop("ablation_id", None)
        if section == "training":
            old, new = (OmegaConf.to_container(v, resolve=True) for v in (old, new))
            for key in ("output_path", "finetune_ckpt_path", "resume_ckpt_path"):
                old.pop(key, None)
                new.pop(key, None)
        if old != new:
            raise SystemExit(f"Resume rejected: {section} differs from saved run")
    if not list(Path(folder).glob("accel_state_step_*/trainer_state.json")):
        raise SystemExit("No completed Accelerate state found")


if __name__ == '__main__':
    folder, configs, name = sys.argv[1:]
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks/dexjocox/la4096'))
    from ablation_config import derive_fields
    with initialize_config_dir(config_dir=configs, version_base=None):
        current = compose(config_name=name)
    check_resume(folder, derive_fields(current))
