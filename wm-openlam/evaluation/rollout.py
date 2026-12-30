"""Generate a conditioned clip and score its future frames when a target exists."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from openlam.inference import load_model, verify
from wan_openlam.metrics import generate, paired_scores
from wan_openlam.sft.media import WIDTHS
from wan_openlam.sft.runtime import encode, network
from wan_openlam.wan.backbone import load_vae


def clip(path: Path) -> np.ndarray:
    """Load a Wan evaluation window as unit-range RGB without quantizing OXE."""
    value = np.load(path, allow_pickle=False)
    if isinstance(value, np.lib.npyio.NpzFile):
        value.close()
        raise ValueError(f"{path}: expected a single RGB array in .npy format")
    if value.shape != (17, 256, 256, 3):
        raise ValueError(f"{path}: expected RGB shape [17,256,256,3], got {value.shape}")
    if value.dtype == np.uint8:
        return value.astype(np.float32) / 255
    if value.dtype != np.dtype("<f4"):
        raise ValueError(f"{path}: expected uint8 or little-endian float32, got {value.dtype}")
    if not np.isfinite(value).all() or value.min() < 0 or value.max() > 1:
        raise ValueError(f"{path}: expected finite float32 RGB values in [0, 1]")
    return value.astype(np.float32, copy=False)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wan", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--teacher", type=Path)
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--head", choices=WIDTHS, help="Native head trained in this checkpoint (default recipe: rt1, nuscenes)")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--commands", type=Path)
    mode.add_argument("--reference", type=Path)
    mode.add_argument("--zero", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--guidance", type=float, default=3.0)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--generate-only", action="store_true")
    a = p.parse_args()
    if a.steps <= 0 or not np.isfinite(a.guidance) or a.guidance < 0:
        raise ValueError("Invalid rollout parameters")
    config = json.loads((a.weights / "config.json").read_bytes())
    if a.reference and config["variant"] == "ablation-a":
        p.error("Reference transfer requires the main model")
    if bool(a.commands) != bool(a.head) or bool(a.teacher) != bool(a.reference):
        p.error("Pair --head with --commands and --teacher with --reference")
    if a.head and a.head not in config.get("native_heads", ("rt1", "nuscenes")):
        p.error(f"Checkpoint has no trained {a.head} command head")
    device = torch.device("cuda")
    rgb = clip(a.target)
    reference = clip(a.reference) if a.reference else None
    if a.verify:
        verify(a.weights)
    model = network(a.wan, device, a.weights)
    vae = load_vae(a.wan, device)
    if a.commands:
        u = np.load(a.commands, allow_pickle=False)
        if a.head not in WIDTHS or u.shape != (16, WIDTHS[a.head]) or not np.isfinite(u).all():
            raise ValueError("Expected one native command per transition for the selected head")
        condition = model.commands(a.head, torch.as_tensor(u, device=device).float()[None])
        arm = "native"
    elif reference is not None:
        teacher = load_model(a.teacher, device, encoder_only=True, check=a.verify)
        condition = encode(reference, teacher, None, device)[1]
        arm = "transfer"
    else:
        condition = torch.zeros(1, 16, 7, 1024, device=device)
        arm = "zero"
    pred = generate(model, vae, rgb[0], condition, a.seed, a.steps, a.guidance, 17)
    a.out.mkdir(parents=True, exist_ok=False)
    np.save(a.out / "prediction.npy", pred, allow_pickle=False)
    report = dict(arm=arm, seed=a.seed, steps=a.steps, guidance=a.guidance)
    if not a.generate_only:
        import lpips
        metric = lpips.LPIPS(net="vgg", version="0.1").eval().to(device)
        scores = paired_scores(pred, rgb, metric, device)
        report["frames"] = scores
        report["mean"] = {k: float(np.mean(v)) for k, v in scores.items()}
    (a.out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
