"""Wan video features, frozen teacher and sharded inference."""
from functools import partial
import json

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@torch.no_grad()
def encode(frames, encoder, vae, device):
    from openlam.inference import encode_views

    t = torch.from_numpy(frames).permute(0, 3, 1, 2).to(device)
    rgb = t.float() / 255 if t.dtype == torch.uint8 else t.float()
    x = F.interpolate(
        rgb, (224, 224), mode="bicubic", align_corners=False, antialias=True
    ).clamp_(0, 1)
    actions = torch.cat(
        [
            encode_views(encoder, block[:, None])[:, 0]
            for block in torch.stack((x[:-1], x[1:]), dim=1).split(4)
        ]
    )
    clean = (
        vae.encode([(2 * rgb - 1).permute(1, 0, 2, 3)])[0] if vae is not None else None
    )
    return clean.unsqueeze(0).float() if clean is not None else None, actions.unsqueeze(
        0
    ).float()


def network(directory, device, weights=None):
    from ..native.modules import model as native
    from ..wan.backbone import validate_dit_config

    from .model import PackedWan

    def attention(q, k, v, k_lens=None, window_size=(-1, -1)):
        if window_size != (-1, -1) or (
            k_lens is not None and not bool((k_lens == k.shape[1]).all())
        ):
            raise ValueError("This runtime supports full-length unmasked attention")
        return (
            F.scaled_dot_product_attention(
                q.to(v.dtype).transpose(1, 2),
                k.to(v.dtype).transpose(1, 2),
                v.transpose(1, 2),
            )
            .transpose(1, 2)
            .contiguous()
            .to(q.dtype)
        )

    native.flash_attention = attention
    # FP32 optimizer parameters, BF16 autocast for DiT forward/backward.
    validate_dit_config(directory)
    if weights is None:
        dit = native.WanModel.from_pretrained(str(directory), torch_dtype=torch.float32)
    else:
        from openlam.inference import assign_weights
        config = json.loads((weights / "config.json").read_bytes())
        if config["architecture"] != "PackedWan":
            raise ValueError("Expected PackedWan weights")
        with torch.device("meta"):
            dit = native.WanModel.from_config(native.WanModel.load_config(str(directory)))
            model = PackedWan(dit, 1024)
        assign_weights(model, weights)
        # Wan stores its complex rotary cache outside the state dict.
        if dit.freqs.is_meta:
            d = dit.dim // dit.num_heads
            dit.freqs = torch.cat([native.rope_params(1024, width)
                                   for width in (d - 4 * (d // 6), 2 * (d // 6), 2 * (d // 6))], dim=1)
        return model.requires_grad_(False).to(device).eval()
    if (dit.dim, len(dit.blocks), tuple(dit.patch_size)) != (3072, 30, (1, 2, 2)):
        raise ValueError("Backbone does not match Wan2.2-TI2V-5B")
    dit.to(device)
    for block in dit.blocks:
        block.forward = partial(checkpoint, block.forward, use_reentrant=False)
    return PackedWan(dit, 1024).to(device)
