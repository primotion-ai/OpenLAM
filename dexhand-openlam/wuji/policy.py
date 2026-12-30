"""Attach per-view heads after a foundation warm start, before restoring policy weights."""

from pathlib import Path

import torch
from omegaconf import OmegaConf
from openwam.model import resolve_architecture_config
from openwam.model.architectures.dual_system.joint_self_attn import (
    DualSystemSelfAttnArchitecture,
)
from openwam.model.architectures.dual_system.mot_driver import DualSystemMoTDriver

from wam_openlam.latent_action.faas82_la4096 import NativeLAArchitecture
from wam_openlam.latent_action.layout import ViewLayout
from .normalization import SCHEMA, validate
from wam_openlam.latent_action.objective import LatentObjective
from wam_openlam.latent_action.sampling import NativeLASampling
from .profiles import PROFILES


class MutualDriver(DualSystemMoTDriver):
    def _build_attention_mask(self, s_video, s_action, video_tokens_per_frame, *, device):
        base = super()._build_attention_mask(
            s_video, s_action, video_tokens_per_frame, device=device
        )
        base[:s_video, s_video:] = True
        base[s_video:, :s_video] = True
        return base


class Policy(NativeLAArchitecture):
    """Accept the shared time-only mask or the full two-field per-view mask."""

    def compute_loss(self, *, la_targets, la_valid, **kwargs):
        views = self.la_backbone.concat_heads.layout.count
        if la_valid.shape == (*la_targets.shape[:2], 1):
            la_valid = la_valid.bool().unsqueeze(-1).expand(-1, -1, views, 2)
        return super().compute_loss(la_targets=la_targets, la_valid=la_valid, **kwargs)


class Inference(NativeLASampling, Policy):
    pass


def check_policy(cfg, profile):
    la = cfg.la
    if (
        ViewLayout.from_config(la) != profile.layout
        or int(la.tokens) != 32 * len(profile.cameras)
        or la.get("steps", 32) != 32
        or la.get("native_dim", 7168) != 7168
        or la.get("expert_dim", la.get("hidden_dim")) != 4096
        or la.get("prediction_type") != "velocity"
        or la.get("loss_weight") != 0.1
        or la.get("attention_mode") != profile.attention_mode
    ):
        raise ValueError(
            "Wrong camera order, projection, attention, horizon, or velocity objective"
        )
    if la.get("normalization") != SCHEMA:
        raise ValueError("Expected train_moments_v1 normalization")
    if "stats" in la:
        record = OmegaConf.to_container(la.stats, resolve=True)
        identity = la.data_identity.labels
    elif "provenance" in cfg and profile.action_dim == 82:
        record = OmegaConf.to_container(cfg.provenance.la_normalization, resolve=True)
        identity = cfg.provenance.la_manifest_sha256
    else:
        raise ValueError("No bound LA normalization statistics")
    stats = validate(record, identity, profile.layout)
    return LatentObjective("velocity", stats["mean"], stats["std"])


def attach(model, profile, objective, *, inference):
    if model.action_backbone.action_dim != profile.action_dim:
        raise ValueError(f"Need {profile.action_dim} action channels")
    if not isinstance(model, DualSystemSelfAttnArchitecture) or hasattr(model, "la_backbone"):
        raise ValueError("Expected a fresh OpenWAM joint self-attention architecture")
    if not isinstance(model, Inference if inference else Policy):
        raise TypeError("Choose the correct policy class before model construction")
    if profile.mutual:
        model._mot_driver = MutualDriver(
            model.video_backbone, model.action_backbone, **model._mot_driver_kwargs
        )
    model.attach_la(weight=0.1, hidden_dim=4096, layout=profile.layout)
    model.la_objective = objective
    return model


def skeleton(path, name, *, foundation=False, baseline=False, with_tokenizer=False):
    """Self-contained OpenWAM safetensors + adjacent config.yaml. No automatic checkpoint search."""
    path = Path(path)
    if path.suffix != ".safetensors" or not path.is_file():
        raise ValueError("Supply an explicit .safetensors file")
    cfg = OmegaConf.load(path.parent / "config.yaml")
    profile = PROFILES[name]
    if foundation and cfg.get("la"):
        raise ValueError("Expected a foundation policy, got a downstream LA policy")
    if not foundation and bool(cfg.get("la")) == baseline:
        raise ValueError("Select the matching baseline or LA policy")
    if not foundation and not baseline:
        objective = check_policy(cfg, profile)
    arch = cfg.model.architecture
    if (
        arch.framework,
        arch.variant,
        arch.action_dim,
        arch.state_dim,
        arch.video_attention_mask_mode,
    ) != (
        "dual_system",
        "joint_self_attn",
        profile.action_dim,
        profile.action_dim,
        "first_frame_causal",
    ):
        raise ValueError("Expected joint_self_attn and a matching pre-adapted action head")
    if name.startswith("wuji") and arch.attention_mask_mode != "mutual":
        raise ValueError("The real-hand recipes start from native V/A mutual")
    if "profile" in cfg and cfg.profile != name:
        raise ValueError("Checkpoint belongs to a different profile")
    resolved = resolve_architecture_config(cfg.model)
    params = dict(resolved.params)
    source = OmegaConf.to_container(cfg.model.video_backbone, resolve=True)
    # Only use the known Wan 2.2 component set. Context-cache readers do not require a tokenizer.
    expected = {
        "dit": "dit.WanModel",
        "vae": "vae.WanVideoVAE38",
        "text_encoder": "text_encoder.WanTextEncoder",
    }
    components = source.get("components", [])
    if len(components) != 3 or {c["attr"]: c["model_class"] for c in components} != {
        k: "openwam.model.video_backbone.wan.models." + v for k, v in expected.items()
    }:
        raise ValueError(
            "Use self-contained Wan2.2 TI2V-5B weights with the original component specs"
        )
    source["model_path"] = None
    if not with_tokenizer:
        source["tokenizer"] = None
    else:
        tk = source["tokenizer"]
        if (
            tk["class"]
            != "openwam.model.video_backbone.wan.models.text_encoder.HuggingfaceTokenizer"
            or tk["subdir"] != "tokenizer/google/umt5-xxl"
        ):
            raise ValueError("Expected the local OpenWAM UMT5 tokenizer")
    video = dict(params.get("video_backbone") or {})
    video.update(_source=source, _ckpt_dir=str(path.parent.resolve()), _materialize_weights=False)
    params["video_backbone"] = video
    # The external checkpoint specifies the original V/A attention mode.
    # P2 inserts the causal block mask at every layer of the joint forward.
    # All parameters are supplied by the checkpoint. Construct large DiTs on meta.
    from accelerate import init_empty_weights

    with init_empty_weights(include_buffers=False):
        cls = DualSystemSelfAttnArchitecture if baseline else (Policy if foundation else Inference)
        model = cls(cfg=params)
    if not foundation and not baseline:
        with init_empty_weights(include_buffers=False):
            attach(model, profile, objective, inference=True)
    if model.action_backbone.action_dim != profile.action_dim:
        raise ValueError(f"Expected an already adapted {profile.action_dim}-D action head")
    return model, cfg


def load(path, name, *, device="cuda", foundation=False, baseline=False, with_tokenizer=False):
    model, cfg = skeleton(
        path, name, foundation=foundation, baseline=baseline, with_tokenizer=with_tokenizer
    )
    model.load_checkpoint(str(path), strict=True)
    from openwam.model.action_backbone.separate_action_dit import (
        precompute_freqs_cis_1d,
    )

    for branch in (model.action_backbone, getattr(model, "la_backbone", None)):
        if branch is not None and branch.freqs.is_meta:
            branch.freqs = precompute_freqs_cis_1d(branch.head_dim, branch.max_action_len)
    if any(t.is_meta for t in [*model.parameters(), *model.buffers()]):
        raise RuntimeError("Incomplete model restore")
    device = torch.device(device)
    model.set_dtype_device(torch.bfloat16 if device.type == "cuda" else torch.float32, device)
    model.init_training_schedulers(1000)
    model.normalizer = None
    return model.eval(), cfg
