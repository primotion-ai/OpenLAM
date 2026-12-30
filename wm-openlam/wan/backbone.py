"""Load the Wan2.2-TI2V-5B components used by both training and rollout."""

import json
from pathlib import Path

import torch

MODEL_ID = "Wan2.2-TI2V-5B"
VAE_FILENAME = "Wan2.2_VAE.pth"
# Fields published in Wan-AI/Wan2.2-TI2V-5B/config.json.
_DIT_CONFIG = {
    "model_type": "ti2v",
    "dim": 3072,
    "num_heads": 24,
    "num_layers": 30,
    "in_dim": 48,
    "out_dim": 48,
}


def validate_dit_config(directory: Path) -> None:
    """Check the model family and latent channels before allocating the backbone."""
    path = directory / "config.json"
    config = json.loads(path.read_bytes())
    for name, expected in _DIT_CONFIG.items():
        if config.get(name) != expected:
            raise ValueError(
                f"{path}: {MODEL_ID} requires {name}={expected!r}, got {config.get(name)!r}"
            )


def load_dit(directory: Path, device: torch.device):
    """Load the same local Wan DiT for fitting and inference."""
    validate_dit_config(directory)
    from ..native.modules.model import WanModel

    network = WanModel.from_pretrained(str(directory))
    if (network.dim, len(network.blocks), tuple(network.patch_size)) != (3072, 30, (1, 2, 2)):
        raise ValueError(f"Loaded network does not match {MODEL_ID}")
    return network.to(device, dtype=torch.bfloat16)


def load_vae(directory: Path, device: torch.device):
    """Load the Wan 2.2 VAE shared by clip caching and generation."""
    from ..native.modules.vae2_2 import Wan2_2_VAE

    return Wan2_2_VAE(vae_pth=str(directory / VAE_FILENAME), device=device)
