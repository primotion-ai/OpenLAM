"""Evaluate second-frame reconstruction on ordered, same-camera RGB pairs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from openlam.inference import load_model


def per_pair(prediction: torch.Tensor, target: torch.Tensor):
    """Return unit RGB MSE and PSNR per pair, before any aggregation."""
    if prediction.shape != target.shape or prediction.ndim != 4 or prediction.shape[1] != 3:
        raise ValueError("Expected equal [batch,3,height,width] tensors")
    mse = (prediction.float() - target.float()).square().mean(dim=(1, 2, 3))
    if not torch.isfinite(mse).all():
        raise FloatingPointError("Nonfinite pair error")
    return mse, -10.0 * mse.double().clamp_min(1e-12).log10()


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--cohort", required=True, help="Local evaluation set identifier")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    if args.out.exists():
        raise FileExistsError(args.out)
    pairs = np.load(args.pairs, mmap_mode="r", allow_pickle=False)
    if (pairs.dtype != np.uint8 or pairs.shape[1:] != (2, 224, 224, 3) or not len(pairs)):
        raise ValueError("Expected nonempty uint8 [N,2,224,224,3] RGB")
    model = load_model(args.weights, args.device, check=args.verify)
    cfg = json.loads((args.weights / "config.json").read_bytes())
    values = []
    for begin in range(0, len(pairs), args.batch):
        rgb = torch.from_numpy(pairs[begin:begin+args.batch].copy())
        x = rgb.permute(0, 1, 4, 2, 3).to(args.device).float() / 255
        with torch.autocast(x.device.type, enabled=x.is_cuda, dtype=torch.bfloat16):
            prediction = model(x)["prediction"]
        mse, psnr = per_pair(prediction, x[:, 1])
        values.append(torch.stack((mse.double(), psnr), 1).cpu().numpy())
    scores = np.concatenate(values)
    with args.pairs.open("rb") as stream:
        cohort_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    report = dict(cohort=args.cohort, pairs=len(pairs), pairs_sha256=cohort_digest,
                  model=cfg["tier"], step=cfg["step"], manifest=cfg["source_manifest_sha256"],
                  mse=float(scores[:, 0].mean()), mean_pair_psnr_db=float(scores[:, 1].mean()))
    args.out.mkdir(parents=True)
    np.savetxt(args.out / "per_pair.csv", scores, delimiter=",", header="mse,psnr_db", comments="")
    (args.out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
