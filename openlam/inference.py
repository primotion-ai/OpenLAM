"""Strict sharded loading, action extraction and reconstruction."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open

from .models.blocks import PositionEncoding, patchify
from .models.config import ExperimentConfig, ModelConfig, TIERS, VQConfig
from .models.v5 import V5LAM
from .models.vq import VQ3B


def build(tier: str) -> V5LAM:
    return V5LAM(ExperimentConfig(ModelConfig(*TIERS[tier])))


def checkpoint_spec(config: dict) -> ModelConfig:
    """Accept standard V5 exports and the 3B controls in Tables 4 and 5."""
    if config["architecture"] != "OpenLAM":
        raise ValueError("Expected OpenLAM weights")
    tier, model = config["tier"], config["model"]
    base = ModelConfig(*TIERS[tier])
    # Locally exported V5 checkpoints predate the nested architecture field.
    architecture = model.get("architecture", "v5")
    if architecture == "native_vq" and tier == "3B":
        spec = VQConfig(*TIERS[tier])
    elif architecture == "v5" and model.get("codebook_size") is None:
        spec = base
        layout = (model["action_tokens"], model["latent_dim"])
        if tier == "3B" and layout in ((1, 1024), (7, 128), (7, 256)):
            spec = replace(base, action_tokens=layout[0], latent_dim=layout[1])
    else:
        raise ValueError(f"Unsupported OpenLAM architecture for {tier}: {architecture}")
    if any(model.get(k, False) for k in ("corrector", "action_head", "effect_head")):
        raise ValueError("Unsupported auxiliary modules")
    if any(k not in model or model[k] != v for k, v in vars(spec).items()):
        raise ValueError("Unsupported model dimensions")
    return spec


def verify(directory: Path) -> None:
    """Check the files listed in a separately authenticated SHA256SUMS."""
    for line in (directory / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if Path(name).name != name:
            raise ValueError(name)
        with (directory / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Checksum mismatch: {name}")


def assign_weights(module: torch.nn.Module, directory: Path) -> None:
    """Assign memory-mapped FP32 tensors without materializing a random model first."""
    index = json.loads((directory / "model.safetensors.index.json").read_bytes())
    mapping = index["weight_map"]
    expected = module.state_dict()
    if set(mapping) != set(expected):
        raise ValueError(f"Unexpected state dict keys: {set(mapping) ^ set(expected)}")
    loaded = {}
    for filename in sorted(set(mapping.values())):
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError(filename)
        with safe_open(str(directory / filename), framework="pt", device="cpu") as f:
            if set(f.keys()) != {k for k, v in mapping.items() if v == filename}:
                raise ValueError(f"Inconsistent index for {filename}")
            for key in f.keys():
                t = f.get_tensor(key)
                if expected[key].shape != t.shape or t.dtype != torch.float32:
                    raise ValueError(key)
                loaded[key] = t
    module.load_state_dict(loaded, strict=True, assign=True)


def load_model(path: str | Path, device: str | torch.device = "cpu", *,
               encoder_only: bool = False, check: bool = False) -> V5LAM | VQ3B:
    directory = Path(path)
    if check:
        verify(directory)
    config = json.loads((directory / "config.json").read_bytes())
    spec = checkpoint_spec(config)
    with torch.device("meta"):
        cls = V5LAM if spec.uses_gaussian_actions else VQ3B
        model = cls(ExperimentConfig(spec))
    partial = config.get("component") == "encoder"
    if partial and not encoder_only:
        raise ValueError("Reconstruction requires the full checkpoint")
    if not partial:
        assign_weights(model, directory)
    if encoder_only:
        for key in ("decoder", "patch_up", "action_up"):
            delattr(model.backbone, key)
    if partial:
        assign_weights(model, directory)
    for layer in model.modules():
        if isinstance(layer, PositionEncoding):
            layer.pos_enc = torch.empty(layer.length, layer.width)
            layer.reset_parameters()
    return model.to(device).requires_grad_(False).eval()


def action_vectors(model: V5LAM | VQ3B, patches: torch.Tensor) -> torch.Tensor:
    """Use all native slots in order, including the post-lookup embeddings for VQ."""
    if isinstance(model, VQ3B):
        return model.actions(patches)[0]
    return model.encode_raw(patches)


@torch.no_grad()
def encode_views(model: V5LAM | VQ3B, images: torch.Tensor) -> torch.Tensor:
    """Unit RGB [B,V,2,3,224,224] to native action vectors [B,V,K,d]."""
    if images.ndim != 6 or images.shape[2:] != (2, 3, 224, 224):
        raise ValueError("Expect [batch,views,2,3,224,224]")
    if not images.is_floating_point() or not torch.all((0 <= images) & (images <= 1)):
        raise ValueError("Expected floating point RGB in [0,1]")
    with torch.autocast(images.device.type, enabled=images.is_cuda, dtype=torch.bfloat16):
        actions = action_vectors(model, patchify(images.flatten(0, 1), model.config.model.patch_size))
    return actions.float().unflatten(0, images.shape[:2])


def image(path: Path) -> torch.Tensor:
    with Image.open(path) as im:
        rgb = im.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
        return torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float() / 255


@torch.inference_mode()
def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--verify", action="store_true")
    p.add_argument(
        "--encoder-only", action="store_true",
        help="Write actions.npy without reconstruction. Accepts an encoder or a full checkpoint.",
    )
    a = p.parse_args(argv)
    model = load_model(a.weights, a.device, encoder_only=a.encoder_only, check=a.verify)
    pair = torch.stack([image(a.first), image(a.second)]).unsqueeze(0).to(a.device)
    if a.encoder_only:
        actions = encode_views(model, pair[:, None])[:, 0]
        prediction = None
    else:
        with torch.autocast(pair.device.type, dtype=torch.bfloat16, enabled=pair.is_cuda):
            result = model(pair)
        actions = result["quantized" if isinstance(model, VQ3B) else "posterior_mean"]
        prediction = result["prediction"]
    a.output.mkdir(parents=True, exist_ok=False)
    np.save(a.output / "actions.npy", actions.float().cpu().numpy())
    if prediction is None:
        return
    frame = prediction[0].float().permute(1, 2, 0).clamp(0, 1)
    Image.fromarray((frame * 255).round().byte().cpu().numpy()).save(a.output / "reconstruction.png")


if __name__ == "__main__":
    main()
