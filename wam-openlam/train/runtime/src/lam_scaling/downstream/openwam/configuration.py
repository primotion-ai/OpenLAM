"""Strict, CPU-only recipes. Human numbering never selects a model implementation."""

from __future__ import annotations

import dataclasses
import math
import re
import types
from dataclasses import dataclass
from pathlib import Path
from typing import get_args, get_origin, get_type_hints

from lam_scaling.settings import load_settings


@dataclass(frozen=True)
class ModelConfig:
    architecture: str
    attention: str
    representation: str
    conditioning: str
    independent_times: bool
    gap: int
    valid_la_dims: int


@dataclass(frozen=True)
class DataConfig:
    protocol: str
    cache: str
    teacher_cache: str | None
    train_windows: int
    val_windows: int
    sampler: str
    validation_cache: str | None = None


@dataclass(frozen=True)
class TeacherConfig:
    step: int
    representation: str
    gap: int


@dataclass(frozen=True)
class ObjectiveConfig:
    video: float
    action: float
    la: float


@dataclass(frozen=True)
class RuntimeConfig:
    training_steps: int
    device_count: int
    micro_batch_per_device: int
    gradient_accumulation_steps: int
    seed: int
    warmup: int
    lr: float
    min_lr: float
    save_every: int
    eval_every: int
    eval_samples: int
    workers: int
    backend: str = "cached_zero2"
    initial_lr: float = 0.0
    speed_profile: str = "off"
    gradient_checkpointing_layers: int | None = None
    context_padding_multiple: int = 1
    lr_decay_steps: int | None = None

    @property
    def global_batch(self) -> int:
        return self.device_count * self.micro_batch_per_device * self.gradient_accumulation_steps


@dataclass(frozen=True)
class InferenceConfig:
    steps: int
    action_shift: float
    la_shift: float
    video_shift: float
    seed: int


@dataclass(frozen=True)
class AssetsConfig:
    foundation: str
    python: str
    dependency: str
    acceptance_receipt: str | None = None
    resume_parent: str | None = None


@dataclass(frozen=True)
class OpenWAMRecipe:
    schema_version: int
    name: str
    backbone: str
    variant: str
    family_id: str
    benchmark: str
    model: ModelConfig
    data: DataConfig
    teacher: TeacherConfig | None
    objective: ObjectiveConfig
    runtime: RuntimeConfig
    inference: InferenceConfig
    assets: AssetsConfig


def _parse(value, annotation, path):
    origin = get_origin(annotation)
    if origin is types.UnionType:
        if value is None and type(None) in get_args(annotation):
            return None
        return _parse(value, next(t for t in get_args(annotation) if t is not type(None)), path)
    if dataclasses.is_dataclass(annotation):
        if not isinstance(value, dict):
            raise ValueError(f"{path}: expected mapping")
        hints = get_type_hints(annotation)
        unknown = set(value) - set(hints)
        if unknown:
            raise ValueError(f"{path}: unknown fields {sorted(unknown)}")
        result = {k: _parse(v, hints[k], f"{path}.{k}") for k, v in value.items()}
        try:
            return annotation(**result)
        except TypeError as error:
            raise ValueError(f"{path}: {error}") from error
    valid = type(value) is annotation
    if annotation is float:
        valid = type(value) in (float, int) and math.isfinite(value)
    if not valid:
        raise ValueError(f"{path}: expected {annotation.__name__}")
    return float(value) if annotation is float else value


def validate(config: OpenWAMRecipe) -> OpenWAMRecipe:
    """Reject unsupported combinations before importing model or simulator dependencies."""
    c, m, d, r = config, config.model, config.data, config.runtime
    if c.schema_version != 1 or c.backbone != "openwam":
        raise ValueError("Unsupported schema/backbone")
    if not re.fullmatch(r"ow\d{2}_[a-z0-9_]+", c.name) or not re.fullmatch(r"OW\d{2}", c.family_id):
        raise ValueError("Use namespaced experiment and family identities")
    if c.benchmark not in {"libero", "robocasa"}:
        raise ValueError("Unsupported benchmark")
    if m.architecture not in {
        "native_video_action",
        "video_la_action",
        "obs_la_action",
        "la_action_control",
    }:
        raise ValueError("Unknown architecture")
    if r.speed_profile not in {"off", "rba_cached", "rba_cached_eager"}:
        raise ValueError("Unknown speed profile")
    if r.gradient_checkpointing_layers is not None and r.gradient_checkpointing_layers < 0:
        raise ValueError("Checkpoint layer count must be nonnegative or null")
    if r.context_padding_multiple < 1:
        raise ValueError("Context padding multiple must be positive")
    native = m.architecture == "native_video_action"
    if native:
        if (c.objective.video, c.objective.action) != (1.0, 1.0):
            raise ValueError("Native cached baseline preserves unit video/action weights")
        if (
            c.variant != "baseline"
            or c.teacher is not None
            or d.teacher_cache is not None
            or m.representation != "none"
            or c.objective.la != 0
        ):
            raise ValueError("Native baseline must have no LA/teacher dependency")
        if (
            d.protocol not in {"robocasa_8100_900", "robocasa_6000_900"}
            or m.conditioning != "native_video"
            or m.attention != "native"
        ):
            raise ValueError("Only the audited cached RoboCasa native recipe is supported")
    else:
        if (
            c.variant != "latent_action"
            or c.teacher is None
            or c.teacher.representation not in {"raw_pre_vq", "posterior_mean"}
            or type(c.teacher.step) is not int or c.teacher.step < 0
            or c.teacher.gap != m.gap
        ):
            raise ValueError("Expected a valid teacher step, representation and matching temporal gap")
        if m.representation not in {
            "raw_slots",
            "mapped_flow",
            "raw_tokens_mlp",
            "projected_tokens_mlp",
            "projected_frame_tokens_mlp",
            "native_frame_linear",
        } or (
            m.gap not in (4, 16)
            and not (m.representation in {"projected_frame_tokens_mlp", "native_frame_linear"} and m.gap == 1)
        ):
            raise ValueError("Unsupported LA representation/gap")
        if m.representation in {"raw_tokens_mlp", "projected_tokens_mlp"} and (
            m.architecture != "video_la_action"
            or c.benchmark != "robocasa"
            or m.gap != 4
            or m.independent_times
            or m.attention != "mutual"
        ):
            raise ValueError("Eight-token LA requires RoboCasa gap4, mutual, shared LA/action time")
        if m.representation in {"projected_frame_tokens_mlp", "native_frame_linear"} and (
            m.architecture != "video_la_action"
            or c.benchmark != "robocasa"
            or d.protocol != "robocasa_3000_900"
            or m.gap != 1
            or m.attention != "mutual"
            or not d.teacher_cache
        ):
            raise ValueError("LA2 requires Human300 10%, dense gap1 teacher cache and mutual MoT")
        if m.valid_la_dims not in (1792, 2688):
            raise ValueError("Unknown camera-slot geometry")
        if m.architecture == "video_la_action":
            if (
                m.attention not in {"oneway", "mutual", "action_video_feedback"}
                or m.conditioning != "native_video"
            ):
                raise ValueError("Invalid three-stream topology")
        elif m.architecture == "obs_la_action":
            if m.conditioning not in {"separate_visual", "unified_context"}:
                raise ValueError("Unknown observation conditioning")
            if (
                m.conditioning == "separate_visual"
                and (m.independent_times or m.attention != "oneway")
            ) or (
                m.conditioning == "unified_context"
                and (not m.independent_times or m.attention not in {"oneway", "bidirectional"})
            ):
                raise ValueError("Unsupported observation/time/mask combination")
        elif m.conditioning != "text_state" or m.independent_times or m.attention != "oneway":
            raise ValueError("Control recipe requires shared-time one-way text/state")
        if m.architecture != "video_la_action" and (
            m.representation != "raw_slots" or m.gap != 4 or c.objective.video != 0
        ):
            raise ValueError("Two-stream recipes have raw gap4 targets and no video objective")
        if m.representation == "mapped_flow" and (
            m.architecture != "video_la_action"
            or m.gap != 4
            or m.independent_times
            or m.attention not in {"mutual", "oneway", "action_video_feedback"}
        ):
            raise ValueError(
                "Mapped flow requires shared LA/action time and a supported three-stream mask"
            )
        if m.gap == 16 and (
            m.attention != "oneway"
            or m.independent_times
            or d.protocol != "libero_tail"
            or not d.teacher_cache
        ):
            raise ValueError("Gap16 requires audited one-way tail data and real endpoint cache")
    protocols = {
        "libero_full": ("libero", 219289, 0, "continuous"),
        "libero_tail": ("libero", 273465, 0, "official_epoch"),
        "robocasa_8100_900": ("robocasa", 7496409, 840449, "continuous"),
        "robocasa_6000_900": ("robocasa", 5546120, 840449, "continuous"),
        "robocasa_3000_900": ("robocasa", 2755803, 840449, "continuous"),
    }
    if (
        d.protocol not in protocols
        or (c.benchmark, d.train_windows, d.val_windows, d.sampler) != protocols[d.protocol]
    ):
        raise ValueError("Cohort/window/sampling identity does not match protocol")
    if (d.protocol in {"robocasa_6000_900", "robocasa_3000_900"}) != bool(d.validation_cache):
        raise ValueError("The subset protocol requires a separate validation cache")
    if d.validation_cache and d.validation_cache == d.cache:
        raise ValueError("The subset training root must not contain validation episodes")
    if (
        not native
        and c.teacher.representation == "posterior_mean"
        and (
            c.benchmark != "robocasa"
            or m.representation not in {"projected_frame_tokens_mlp", "native_frame_linear"}
            or m.gap != 1
        )
    ):
        raise ValueError("V5 posterior_mean requires the gap-one LA2 recipe")
    if not native and (
        (c.benchmark == "libero" and m.valid_la_dims != 1792)
        or (c.benchmark == "robocasa" and m.valid_la_dims != 2688)
    ):
        raise ValueError("Latent action dimensions do not match the camera layout")
    if (
        c.benchmark == "robocasa"
        and not native
        and m.representation
        not in {
            "mapped_flow",
            "raw_tokens_mlp",
            "projected_tokens_mlp",
            "projected_frame_tokens_mlp",
            "native_frame_linear",
        }
    ):
        raise ValueError("Unsupported RoboCasa LA representation")
    if d.protocol == "libero_tail" and (
        m.architecture != "video_la_action" or r.gradient_accumulation_steps != 1
    ):
        raise ValueError("Tail protocol supports three-stream accumulation=1 only")
    if r.backend != "cached_zero2" or any(
        getattr(r, k) <= 0
        for k in (
            "training_steps",
            "device_count",
            "micro_batch_per_device",
            "gradient_accumulation_steps",
            "save_every",
        )
    ):
        raise ValueError("Invalid runtime backend/budget/batch")
    if (
        not 0 <= r.warmup <= r.training_steps
        or not 0 < r.min_lr <= r.lr
        or not 0 <= r.initial_lr <= r.lr
        or (r.initial_lr > 0 and r.warmup < 2)
        or r.workers < 0
        or r.eval_every < 0
        or r.eval_samples < 0
    ):
        raise ValueError("Invalid schedule/loader/evaluation settings")
    if r.lr_decay_steps is not None and not (r.warmup <= r.lr_decay_steps <= r.training_steps):
        raise ValueError("LR decay budget must lie between warmup and training budget")
    if r.eval_every and (not d.val_windows or not 0 < r.eval_samples <= d.val_windows):
        raise ValueError("Validation requires a real held-out cohort and valid sample count")
    if any(v < 0 for v in dataclasses.asdict(c.objective).values()) or c.objective.action <= 0:
        raise ValueError("Invalid objective weights")
    inf = c.inference
    if inf.steps <= 0 or min(inf.action_shift, inf.la_shift, inf.video_shift) <= 0:
        raise ValueError("Invalid inference schedule")
    expected_la = 1.0 if m.conditioning == "unified_context" else 5.0
    if (inf.action_shift, inf.la_shift, inf.video_shift) != (5.0, expected_la, 5.0):
        raise ValueError(
            "This revision preserves historical inference shifts; new schedules need validation"
        )
    return c


def load_config(path: Path) -> OpenWAMRecipe:
    """Load one complete versioned YAML, rejecting unknown and mistyped fields."""
    return validate(_parse(load_settings(path), OpenWAMRecipe, "recipe"))
