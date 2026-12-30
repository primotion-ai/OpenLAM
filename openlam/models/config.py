"""Native dimensions of the released OpenLAM models."""
from dataclasses import dataclass

TIERS = {
    "1B": (1792, 28, 11),
    "3B": (3072, 48, 11),
    "7B": (4608, 72, 12),
    "14B": (5760, 90, 15),
}


@dataclass(frozen=True)
class ModelConfig:
    width: int
    heads: int
    depth: int
    image_size: int = 224
    patch_size: int = 14
    latent_dim: int = 1024
    action_tokens: int = 7
    posterior_logvar_limit: float = 8.0

    @property
    def uses_gaussian_actions(self) -> bool:
        return True


@dataclass(frozen=True)
class VQConfig(ModelConfig):
    """The 3B vector-quantized control in Table 5."""

    posterior_logvar_limit: None = None
    codebook_size: int = 256

    @property
    def uses_gaussian_actions(self) -> bool:
        return False


@dataclass(frozen=True)
class ExperimentConfig:
    model: ModelConfig
