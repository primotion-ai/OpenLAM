"""Settings shared by the LA4096 trainer and the native DexJoCo-X policy bridge."""
from openwam.model.latent_action.layout import ViewLayout
from omegaconf import OmegaConf

from la_data import CAMERAS
from ablation_config import derive_fields, finite, positive_int, validate_ablation_config


def validate_policy_config(cfg):
    target = cfg.la.get("prediction_type", "velocity")
    kind = cfg.la.get("normalization", "none")
    if (target, kind) not in {("velocity", "none"), ("velocity", "train_moments_v1"), ("x0", "train_moments_v1")}:
        raise ValueError(f"Unsupported LA objective: {target}, {kind}")
    width = cfg.la.hidden_dim
    positive_int("la.hidden_dim", width)
    if cfg.la.get("token_layout", "concat") not in ("concat", "per_view"):
        raise ValueError("Unknown LA token layout")
    layout = ViewLayout.from_config(cfg.la)
    layout.indices_in(CAMERAS)
    weight = cfg.la.loss_weight
    finite("la.loss_weight", weight)
    la_fields = {
        "implementation": f"native14b_concat{width}_linear",
        "tail_input": "repeat_last_transition", "representation": "posterior_mean",
        "hidden_dim": width, "ffn_dim": 4 * width, "projection_type": "linear",
        "joint_attention_dim": 3072,
        "tokens": 32, "loss_weight": weight, "independent_timestep": True, "frame_gap": 1,
    }
    if layout.separate_tokens:
        if layout.cameras != CAMERAS or kind != "train_moments_v1":
            raise ValueError("Per-view preset requires three ordered cameras and standardized labels")
        attention = cfg.la.attention_mode
        if attention not in ("modality_causal", "video_la_mutual", "full_mutual"):
            raise ValueError(f"Unknown per-view attention mode: {attention}")
        mutual = attention == "full_mutual"
        la_fields.update(implementation=f"native14b_per_view{width}_linear", tokens=32 * layout.count,
                         per_view_input_dim=7 * 1024,
                         attention_mode=attention)
    for field in ("concat_input_dim", "noise_space_dim"):
        if cfg.la.get(field, layout.dim) != layout.dim:
            raise ValueError(f"la.{field} disagrees with la.cameras")
    expected = {f"la.{key}": value for key, value in la_fields.items()}
    expected.update({
        "model.architecture.action_dim": 82, "model.architecture.state_dim": 82,
        "dataloader.camera_layout": list(CAMERAS), "dataloader.normalize_mode": "quantile",
        "dataloader.num_frames": 33, "dataloader.video_stride": 4,
        "dataloader.height": 384, "dataloader.width": 320,
    })
    if layout.separate_tokens:
        expected["model.architecture.attention_mask_mode"] = "mutual" if mutual else "action_sees_video"
    elif cfg.la.get("attention_mode", "mutual") != "mutual":
        raise ValueError("Unknown attention mode on the original concatenated heads")
    if kind == "train_moments_v1":
        expected["dataloader.type"] = "dexjocox_faas82_la4096_clean50k"
    for key, value in expected.items():
        actual = OmegaConf.select(cfg, key)
        if actual != value:
            raise ValueError(f"Expected {key}={value!r}, found {actual!r}")
    if cfg.downstream.get("ablation_id") is not None:
        return validate_ablation_config(cfg)

def composed_policy_config(preset="dexjocox-la4096"):
    import os
    from hydra import compose, initialize_config_dir
    from pathlib import Path
    root = Path(__file__).resolve().parents[3]
    configs = os.environ.get("DEXJOCO_CONFIG_DIR", str(root / "presets/downstream"))
    with initialize_config_dir(config_dir=configs, version_base=None):
        cameras = os.environ.get("OPENWAM_LA_CAMERAS")
        cfg = compose(config_name=preset, overrides=[f"la.cameras={cameras}"] if cameras else [])
        return derive_fields(cfg) if cfg.downstream.get("ablation_id") is not None else cfg

def checkpoint_objective(cfg):
    from openwam.model.latent_action.objective import LatentObjective
    from label_stats import validate

    target = cfg.la.get("prediction_type", "velocity")
    if cfg.la.get("normalization", "none") == "none":
        return LatentObjective(target)
    record = OmegaConf.select(cfg, "provenance.la_normalization")
    if record is None:
        raise ValueError("Checkpoint is missing fitted LA statistics")
    stats = validate(OmegaConf.to_container(record, resolve=True), cfg.provenance.la_manifest_sha256, ViewLayout(cfg.la.cameras))
    return LatentObjective(target, stats["mean"], stats["std"])
