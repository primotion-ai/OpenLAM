"""Future-frame scoring and anchor-only generation."""
from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F


def ssim(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """11x11 Gaussian, sigma=1.5, valid convolution, RGB mean, no padding/clamping."""
    axis = torch.arange(11, device=prediction.device, dtype=torch.float32) - 5
    gaussian = torch.exp(-axis.square() / (2 * 1.5**2))
    gaussian /= gaussian.sum()
    kernel = (gaussian[:, None] * gaussian[None, :]).expand(3, 1, 11, 11).contiguous()
    x, y = prediction.float(), target.float()
    mx, my = F.conv2d(x, kernel, groups=3), F.conv2d(y, kernel, groups=3)
    vx = F.conv2d(x * x, kernel, groups=3) - mx.square()
    vy = F.conv2d(y * y, kernel, groups=3) - my.square()
    xy = F.conv2d(x * y, kernel, groups=3) - mx * my
    return (
        ((2 * mx * my + 0.01**2) * (2 * xy + 0.03**2))
        / ((mx.square() + my.square() + 0.01**2) * (vx + vy + 0.03**2))
    ).mean((1, 2, 3))


def generate(model, vae, first, actions, seed, steps, guidance, window):
    """Only the target anchor and action sequence can enter the sampler."""
    device = actions.device
    rng = torch.Generator(device=device).manual_seed(seed)
    images = [torch.from_numpy(first).to(device).permute(2, 0, 1)]
    for block in actions.split(window - 1, dim=1):
        count = block.shape[1]
        first_z = vae.encode([(images[-1] * 2 - 1)[:, None]])[0][:, 0]
        noise = torch.randn(
            1,
            first_z.shape[0],
            1 + count // 4,
            *first_z.shape[1:],
            generator=rng,
            device=device,
        )
        with torch.autocast(device.type, dtype=torch.bfloat16):
            state = model.rollout(first_z[None], block, noise, steps, guidance)
        decoded = vae.decode([state[0]])[0].float().permute(1, 0, 2, 3)
        if len(decoded) != count + 1 or not torch.isfinite(decoded).all():
            raise ValueError("Invalid Wan decode")
        images.extend(((decoded[1:] + 1) / 2).clamp(0, 1).unbind())
    return torch.stack(images).permute(0, 2, 3, 1).cpu().numpy()


def paired_scores(rgb, reference, lpips_net, device):
    x, y = [
        torch.from_numpy(a[1:]).to(device).permute(0, 3, 1, 2) for a in (rgb, reference)
    ]
    values = defaultdict(list)
    for a, b in zip(x.split(8), y.split(8), strict=True):
        mse = (a - b).square().mean((1, 2, 3))
        for key, scores in {
            "psnr": -10 * mse.double().clamp_min(1e-12).log10(),
            "ssim": ssim(a, b),
            "lpips_vgg": lpips_net(2 * a - 1, 2 * b - 1).flatten(),
        }.items():
            values[key].extend(scores.tolist())
    return dict(values)
