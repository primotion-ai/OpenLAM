"""Offline, dense, synchronized policy inference. Returns one normalized action chunk."""

import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .profiles import PROFILES


def dense_schedule(model, steps):
    if steps < 1:
        raise ValueError("Positive denoising step count required")
    model.video_scheduler.set_timesteps(steps, shift=model.video_backbone.shift_video or 5.0)
    model.action_scheduler.set_timesteps(steps, shift=model.action_backbone.shift_action or 5.0)
    v = model.video_scheduler.timesteps.tolist() + [0.0]
    a = model.action_scheduler.timesteps.tolist() + [0.0]
    return list(zip(v, a, strict=True))


@torch.inference_mode()
def predict(
    model,
    profile,
    picture,
    prompt,
    context,
    proprio,
    active,
    cameras,
    *,
    baseline=False,
    steps=20,
    seed=42,
):
    from PIL import Image

    spec = PROFILES[profile]
    if picture.dtype != np.uint8 or picture.shape != (384, 320, 3):
        raise ValueError("Expected uint8 [384,320,3] canvas")
    if (
        proprio.shape != (spec.action_dim,)
        or active.shape != (spec.action_dim,)
        or active.dtype != torch.bool
        or not bool(active.any())
        or not torch.isfinite(proprio).all()
    ):
        raise ValueError("Invalid proprioception or active action mask")
    if (
        context.ndim != 2
        or not 0 < len(context) <= 512
        or context.shape[1] != 4096
        or not torch.isfinite(context).all()
    ):
        raise ValueError("Expected unpadded context for this exact prompt")
    if cameras.dtype != torch.bool or cameras.shape != (len(spec.cameras),) or not cameras.any():
        raise ValueError("Supply an ordered camera mask with a real observation")
    if hasattr(model, "la_backbone") == baseline:
        raise ValueError("Wrong policy type")
    device = model.device
    cache = {
        prompt: (
            context.to(device=device, dtype=model.dtype)[None],
            torch.tensor([len(context)], device=device),
        )
    }
    kwargs = {} if baseline else dict(camera_mask=tuple(cameras.tolist()))
    result = model.generate(
        dense_schedule(model, steps),
        prompt,
        first_frame_image=Image.fromarray(picture),
        num_frames=9,
        action_num_frames=33,
        height=384,
        width=320,
        seed=seed,
        num_inference_steps=steps,
        shift=model.video_backbone.shift_video or 5.0,
        tiled=False,
        decode_video=False,
        prompt_embed_cache=cache,
        proprio=proprio[None].to(device=device, dtype=model.dtype),
        active_action_mask=active.to(device),
        **kwargs,
    )
    actions = np.asarray(result["actions"], dtype=np.float32)
    if actions.shape != (32, spec.action_dim) or not np.isfinite(actions).all():
        raise RuntimeError("Invalid action predictions")
    return actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--baseline", action="store_true")
    for name in ("checkpoint", "input", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--prompt", required=True, help="Formatted prompt matching the cached embedding"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=20)
    a = parser.parse_args()
    from .policy import load

    model, _ = load(a.checkpoint, a.profile, device=a.device, baseline=a.baseline)
    row = load_file(a.input)
    picture = row.pop("picture").cpu().numpy()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=model.device.type == "cuda"):
        result = predict(
            model,
            a.profile,
            picture,
            a.prompt,
            **row,
            baseline=a.baseline,
            steps=a.steps,
            seed=a.seed,
        )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("xb") as f:
        np.save(f, result, allow_pickle=False)
    print("Normalized action chunk", result.shape)


if __name__ == "__main__":
    main()
