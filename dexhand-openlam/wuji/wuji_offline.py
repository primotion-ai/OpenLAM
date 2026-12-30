"""Offline Wuji inference from one synchronized observation with the policy's statistics."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from openlam.export import digest

from .infer import predict
from .prepare_wuji import canvas, load_array
from .profiles import WUJIVIEWS
from .wuji_actions import SLOTS, decode, normalize, read_stats


def observation(episode: Path, frame: int, stats: dict):
    """Align the image canvas, per-view validity mask and absolute EEF state."""
    images, visible, state = [
        load_array(episode / f"{key}.npy") for key in ("rgb", "available", "state")
    ]
    if frame < 0 or not 0 <= frame < len(images):
        raise ValueError("Frame is outside this episode")
    if (
        images.dtype != np.uint8
        or images.ndim != 5
        or images.shape[1] != 3
        or images.shape[-1] != 3
    ):
        raise ValueError(
            "Expected uint8 [T,3,H,W,3] RGB in top, left wrist, right wrist order"
        )
    if (
        visible.dtype != np.bool_
        or visible.shape != images.shape[:2]
        or not visible[frame].any()
    ):
        raise ValueError(
            "Supply a boolean [T,3] availability array with a real view at this frame"
        )
    if state.shape != (len(images), 58):
        raise ValueError(
            "Expected synchronized [T,58] SDK flange and finger coordinates"
        )
    return policy_input(state[frame], images[frame], visible[frame], stats)


def policy_input(state, images, visible, stats):
    """Accept a single raw snapshot in exactly the same order as a training episode."""
    images, visible, state = map(np.asarray, (images, visible, state))
    if (
        images.dtype != np.uint8
        or images.ndim != 4
        or images.shape[0] != 3
        or images.shape[-1] != 3
        or min(images.shape[1:3]) < 1
    ):
        raise ValueError("Expected three uint8 RGB slots")
    if visible.dtype != np.bool_ or visible.shape != (3,) or not visible.any():
        raise ValueError("Supply the three view flags with at least one real camera")
    if state.shape != (58,) or not np.isfinite(state).all():
        raise ValueError("Expected an unnormalized EEF58 observation")
    active = torch.zeros(80, dtype=torch.bool)
    active[SLOTS] = True
    return dict(
        picture=np.asarray(canvas(images, visible, WUJIVIEWS)),
        cameras=torch.from_numpy(visible.copy()),
        proprio=torch.from_numpy(normalize(state, stats, "state")),
        active=active,
    )


def policy_files(folder: Path):
    info = json.loads((folder / "run.json").read_text())
    name = info["weight_file"]
    if name not in {"checkpoint_step_5000.safetensors", "model.safetensors"}:
        raise ValueError("Unexpected policy filename")
    if info["profile"] != "wuji_three" or tuple(info["cameras"]) != WUJIVIEWS:
        raise ValueError("Wrong Wuji view layout")
    stats_path = folder / "normalization_stats.json"
    if digest(stats_path) != info["stats_sha256"]:
        raise ValueError("Statistics do not belong to this policy")
    if info["action_horizon"] != 32 or info["denoising_steps"] != 20:
        raise ValueError("Expected a 32-control Wuji policy with 20 denoising steps")
    return info, read_stats(stats_path)


class Policy:
    """Keep the OpenWAM generator and one exact task embedding resident."""

    platform = "wuji"

    @torch.inference_mode()
    def __init__(self, weights, *, device="cuda"):
        from openwam.model.video_backbone.wan import encode

        from .policy import load

        weights = Path(weights)
        info, self.stats = policy_files(weights)
        self.prompt = info["formatted_prompt"]
        self.baseline = info["teacher"] == "none"
        self.steps = info["denoising_steps"]
        self.model, _ = load(
            weights / info["weight_file"],
            "wuji_three",
            baseline=self.baseline,
            device=device,
            with_tokenizer=True,
        )
        with self._autocast():
            hidden, lengths = encode.encode_text(
                [self.prompt],
                tokenizer=self.model.video_backbone._tokenizer,
                text_encoder=self.model.video_backbone.text_encoder,
                device=self.model.device,
            )
            self.context = hidden[0, : int(lengths[0])].clone()

    def _autocast(self):
        return torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=self.model.device.type == "cuda"
        )

    @torch.inference_mode()
    def predict(self, state, images, visible, *, seed=42):
        return self.predict_prepared(
            policy_input(state, images, visible, self.stats), seed=seed
        )

    @torch.inference_mode()
    def predict_prepared(self, inputs, *, seed):
        with self._autocast():
            actions = predict(
                self.model,
                "wuji_three",
                prompt=self.prompt,
                context=self.context,
                baseline=self.baseline,
                steps=self.steps,
                seed=seed,
                **inputs,
            )
        return decode(actions, self.stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "input", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    policy = Policy(args.weights, device=args.device)
    inputs = observation(args.input, args.frame, policy.stats)
    result = policy.predict_prepared(inputs, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.save(stream, result, allow_pickle=False)
    print("Offline EEF and finger commands", result.shape)


if __name__ == "__main__":
    main()
