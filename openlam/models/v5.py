"""V1 encoder/decoder with configurable Gaussian actions and no VQ."""

from torch import Tensor

from .blocks import patchify
from .gaussian import bound_posterior, sample_posterior
from .lam import LatentActionModel


class V5LAM(LatentActionModel):
    """Reuse native attention and action-token concatenation; replace only the bottleneck."""

    def posterior(self, patches: Tensor) -> tuple[Tensor, Tensor]:
        """Return diagonal Gaussian mean/log variance, both shaped [batch, slots, latent_dim]."""
        if patches.ndim != 4 or patches.shape[1] != 2:
            raise ValueError("V5 requires one directed frame pair")
        features = self.encode_action_features(patches)
        return bound_posterior(
            self.backbone.to_mean(features).squeeze(1),
            self.backbone.to_logvar(features).squeeze(1),
            self.config.model.posterior_logvar_limit,
        )

    def encode_raw(self, patches: Tensor) -> Tensor:
        """Expose the deterministic posterior mean without any codebook lookup."""
        return self.posterior(patches)[0]

    def forward(self, rgb: Tensor, stream: str = "base") -> dict[str, Tensor]:
        """Sample during training; use the mean for evaluation and frozen reconstruction."""
        size = self.config.model.image_size
        if (
            stream not in {"base", "reconstruction"}
            or rgb.ndim != 5
            or rgb.shape[1:] != (2, 3, size, size)
        ):
            raise ValueError("V5 expects a directed RGB pair at the configured resolution")
        patches = patchify(rgb, self.config.model.patch_size)
        mean, logvar = self.posterior(patches)
        action = sample_posterior(mean, logvar) if self.training and stream == "base" else mean
        return {
            "prediction": self.decode(action, patches[:, 0], size, size),
            "target": rgb[:, 1],
            "posterior_mean": mean,
            "posterior_logvar": logvar,
        }
