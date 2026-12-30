"""V5 components shared by training, LARY and the video teacher."""
import torch
from torch import Tensor, nn

from .blocks import Transformer, unpatchify
from .config import ExperimentConfig, ModelConfig, VQConfig


class ZeroLinear(nn.Linear):
    """A residual corrector starts as the identity, including after FSDP materialization."""

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)


class Backbone(nn.Module):
    """Native encoder and decoder with the checkpoint's action bottleneck."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        patch_dim = 3 * config.patch_size**2
        capacity = (config.image_size // config.patch_size) ** 2 + config.action_tokens
        self.action_latent = nn.Parameter(torch.empty(1, 1, config.action_tokens, patch_dim))
        nn.init.uniform_(self.action_latent, -1.0, 1.0)
        self.encoder = Transformer(
            patch_dim,
            config.width,
            config.latent_dim,
            config.depth,
            config.heads,
            capacity,
            temporal=True,
        )
        if isinstance(config, VQConfig):
            from .vq import VectorQuantizer

            self.to_codebook = nn.Linear(config.width, config.latent_dim)
            self.vector_quantizer = VectorQuantizer(config.codebook_size, config.latent_dim)
        else:
            self.to_mean = nn.Linear(config.width, config.latent_dim)
            self.to_logvar = ZeroLinear(config.width, config.latent_dim)
        self.patch_up = nn.Linear(patch_dim, config.width)
        self.action_up = nn.Linear(config.latent_dim, config.width)
        # Native construction consumed this initialization before removing the
        # unused projection. Preserve that RNG order without retaining parameters.
        unused_projection = nn.Linear(config.latent_dim, config.width)
        del unused_projection
        self.decoder = Transformer(
            config.width,
            config.width,
            patch_dim,
            config.depth,
            config.heads,
            capacity,
            temporal=False,
        )



class LatentActionModel(nn.Module):
    """Shared transformer with the original checkpoint key layout."""

    def __init__(self, config: ExperimentConfig) -> None:
        super().__init__()
        self.config = config
        self.backbone = Backbone(config.model)

    def encode_action_features(self, patches: Tensor) -> Tensor:
        """Retain native temporal attention and the second frame's action-slot features."""
        batch, frames = patches.shape[:2]
        action = self.backbone.action_latent.expand(batch, frames, -1, -1)
        encoded = self.backbone.encoder(torch.cat([action, patches], dim=2))
        return encoded[:, 1:, : self.config.model.action_tokens]

    def decode(self, quantized: Tensor, current: Tensor, height: int, width: int) -> Tensor:
        """Concatenate configured action tokens and current RGB patches for the native decoder."""
        model = self.backbone
        tokens = torch.cat(
            [model.action_up(quantized.unsqueeze(1)), model.patch_up(current.unsqueeze(1))], 2
        )
        count = self.config.model.action_tokens
        patches = model.decoder(tokens)[:, :, count : count + current.shape[1]].sigmoid()
        return unpatchify(patches, self.config.model.patch_size, height, width).squeeze(1)
