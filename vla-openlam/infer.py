"""One offline prediction. No server, controller, execution or robot connection."""

import argparse
import dataclasses
import json
from pathlib import Path

import jax
import numpy as np
from openpi.models import model as model_api
from openpi.models.pi0_config import Pi0Config
from openpi.shared.nnx_utils import module_jit

from openlam.export import digest

from .episodes import CAMERAS, decode_actions, observation, read_stats
from .joint_model import LatentPi05Config
from .tokenizer import LocalTokenizer


def read_config(path):
    cfg = json.loads((path / "model_config.json").read_text())
    # The first shared-head exports predate the explicit projection field.
    if "latent_cameras" in cfg:
        cfg.setdefault("projection", "shared")
    cls = LatentPi05Config if "latent_cameras" in cfg else Pi0Config
    allowed = {f.name for f in dataclasses.fields(cls) if f.init}
    if set(cfg) - allowed - {"pytorch_compile_mode"}:
        raise ValueError("Unknown policy settings")
    config = cls(**{k: v for k, v in cfg.items() if k in allowed})
    if (
        not config.pi05
        or config.action_horizon != 50
        or config.action_dim != 32
        or config.max_token_len != 200
    ):
        raise ValueError("Expected a pi0.5 50-step model")
    if cls is LatentPi05Config and (
        config.attention_mode,
        config.token_layout,
        config.latent_width,
        config.latent_projected_dim,
    ) != ("modality_causal", "la_action_blocks", 1024, 2048):
        raise ValueError("These exports require the three-camera P2 policy")
    return config


def _load(path):
    config = read_config(path)
    safe = path / "model.safetensors"
    if safe.is_file():
        from .portable import load_params

        params = load_params(safe, jax.devices()[0])
    else:
        params = model_api.restore_params(
            path / "params",
            dtype=None,
            sharding=jax.sharding.SingleDeviceSharding(jax.devices()[0]),
        )
    network = config.load(params, remove_extra_params=False)
    network.eval()
    return network


def load_policy(path):
    return module_jit(_load(path).sample_actions)


def prefix_sampler(network):
    if hasattr(network, "joint_suffix"):
        return module_jit(network.sample_actions, static_argnames=("num_steps",))
    from types import MethodType

    from .piper_prefix import sample_baseline

    return module_jit(
        MethodType(sample_baseline, network), static_argnames=("num_steps",)
    )


class Policy:
    """Load the weights, tokenizer and normalization once for repeated predictions."""

    def __init__(self, weights, tokenizer, *, stats=None, prompt=None, platform=None):
        weights, tokenizer = Path(weights), Path(tokenizer)
        run = weights / "run.json"
        info = json.loads(run.read_text()) if run.is_file() else {}
        self.platform = info.get("platform", platform)
        if platform is not None and self.platform != platform:
            raise ValueError("Selected robot and checkpoint disagree")
        if self.platform not in (None, "yam", "piper"):
            raise ValueError("Expected a YAM or Piper policy")
        if tuple(info.get("cameras", CAMERAS)) != CAMERAS:
            raise ValueError("View layout differs from training")
        if (
            info.get("denoising_steps", 10) != 10
            or info.get("action_horizon", 50) != 50
        ):
            raise ValueError("Expected ten denoising steps and a 50-action prediction")
        self.prompt = prompt or info.get("prompt")
        if not self.prompt:
            raise ValueError("Supply the exact task prompt")
        if (
            info.get("tokenizer_sha256")
            and digest(tokenizer) != info["tokenizer_sha256"]
        ):
            raise ValueError("Tokenizer differs from SFT")
        stats_file = Path(stats) if stats is not None else weights / "norm_stats.json"
        if stats is None and not stats_file.is_file():
            candidates = list((weights / "assets").glob("*/norm_stats.json"))
            if len(candidates) != 1:
                raise ValueError("Supply the exact statistics file with --stats")
            stats_file = candidates[0]
        if "stats_sha256" in info and info["stats_sha256"] != digest(stats_file):
            raise ValueError("The supplied stats do not belong to this export")
        self.stats = read_stats(stats_file)
        self.tokenizer = LocalTokenizer(tokenizer)
        network = _load(weights)
        self.sample = module_jit(network.sample_actions)
        self.sample_prefix = (
            prefix_sampler(network) if self.platform == "piper" else None
        )

    def predict(self, state, images, *, seed=7000, committed=None):
        state = np.array(state, dtype=np.float32, copy=True)
        enc = observation(state, images, self.prompt, self.stats, self.tokenizer)
        enc = jax.tree.map(lambda x: jax.device_put(x[None]), enc)
        kwargs = {}
        sample = self.sample
        if committed is not None:
            if self.platform != "piper":
                raise ValueError("Only Piper accepts sender-confirmed prefixes")
            from .piper_prefix import encode_prefix

            committed, kwargs = encode_prefix(committed, state, self.stats)
            sample = self.sample_prefix
        raw = sample(
            jax.random.key(seed),
            model_api.Observation.from_dict(enc),
            num_steps=10,
            **kwargs,
        )
        actions = decode_actions(np.asarray(raw)[0], state, self.stats)
        if self.platform == "piper":
            actions[:, [6, 13]] = np.clip(actions[:, [6, 13]], 0, 0.1)
        if committed is not None and not np.allclose(
            actions[: len(committed)], committed, atol=2e-6, rtol=0
        ):
            raise ValueError("Sampler did not preserve the committed prefix")
        return actions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--platform", choices=("yam", "piper"), help="For exports without a platform"
    )
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument(
        "--stats", type=Path, help="Explicit norm_stats.json for legacy exports"
    )
    p.add_argument("--input", required=True, type=Path, help="Episode directory")
    p.add_argument("--frame", type=int, default=0)
    p.add_argument(
        "--committed", type=Path, help="Piper prefix from measured send history (.npy)"
    )
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--prompt", help="Required for existing exports without run.json")
    p.add_argument("--seed", type=int, default=7000)
    a = p.parse_args()
    if a.frame < 0:
        p.error("Choose a nonnegative frame")

    def frame(name):
        return np.load(a.input / (name + ".npy"), allow_pickle=False, mmap_mode="r")[
            a.frame
        ].copy()

    state = frame("state").astype(np.float32)
    policy = Policy(
        a.weights, a.tokenizer, stats=a.stats, prompt=a.prompt, platform=a.platform
    )
    prefix = np.load(a.committed, allow_pickle=False) if a.committed else None
    actions = policy.predict(
        state, {c: frame(c) for c in CAMERAS}, seed=a.seed, committed=prefix
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("xb") as f:
        np.save(f, actions, allow_pickle=False)
    print(f"Saved {actions.shape} offline actions")


if __name__ == "__main__":
    main()
