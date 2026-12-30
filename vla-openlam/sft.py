"""Full-parameter pi0.5 SFT. Run from the repository root in an OpenPI environment."""

import argparse
import dataclasses
import json
import shutil
import tempfile
from pathlib import Path

import jax
import numpy as np
import orbax.checkpoint as ocp
from flax import nnx, traverse_util
from openpi.models.pi0_config import Pi0Config
from openpi.shared import array_typing as at
from openpi.training import optimizer, sharding, utils, weight_loaders

from openlam.export import digest

from .checkpoint import restore_training, save_training
from .episodes import Dataset, make_batch, read_stats
from .la_weights import LatentBaseWeightLoader
from .tokenizer import LocalTokenizer
from .train import compile_train_step, yam_config


@dataclasses.dataclass(frozen=True)
class Recipe:
    model: Pi0Config
    la_loss_weight: float
    batch_size: int = 128
    ema_decay: float = 0.99

    @property
    def trainable_filter(self):
        return nnx.Param


def recipe(projection, weight):
    if projection == "none":
        if weight != 0:
            raise ValueError("A pure pi0.5 baseline requires --la-weight 0")
        return Recipe(
            Pi0Config(
                pi05=True,
                action_dim=32,
                action_horizon=50,
                max_token_len=200,
                discrete_state_input=True,
            ),
            0.0,
        )
    if weight not in (0.1, 0.5, 1.0):
        raise ValueError("Use LA coefficient 0.1, 0.5 or 1")
    return Recipe(dataclasses.replace(yam_config(), projection=projection), weight)


def initialize(cfg, init_key, mesh, loader, *, resume=None, contract=None, decay_steps=20000):
    """Adapted from OpenPI scripts/train.py, restricted to full SFT and local checkpoints."""
    lr = optimizer.CosineDecaySchedule(
        warmup_steps=500, peak_lr=2e-5, decay_steps=decay_steps, decay_lr=2e-6
    )
    adam = optimizer.AdamW(b1=0.9, b2=0.95, eps=1e-8, weight_decay=1e-10, clip_gradient_norm=1.0)
    tx = optimizer.create_optimizer(adam, lr, weight_decay_mask=None)

    def init(key, partial=None):
        _, model_key = jax.random.split(key)
        model = cfg.model.create(model_key)
        if partial is not None:
            graph, state = nnx.split(model)
            state.replace_by_pure_dict(partial)
            model = nnx.merge(graph, state)
        params = nnx.state(model)
        return utils.TrainState(
            step=0,
            params=params,
            model_def=nnx.graphdef(model),
            tx=tx,
            opt_state=tx.init(params.filter(cfg.trainable_filter)),
            ema_decay=cfg.ema_decay,
            ema_params=params,
        )

    abstract = jax.eval_shape(init, init_key)
    layout = sharding.fsdp_sharding(abstract, mesh)
    if resume:
        return restore_training(resume, abstract, layout, contract), layout
    shapes = abstract.params.to_pure_dict()
    loaded = loader.load(shapes)
    at.check_pytree_equality(expected=shapes, got=loaded, check_shapes=True, check_dtypes=True)
    partial = traverse_util.unflatten_dict(
        {
            k: v
            for k, v in traverse_util.flatten_dict(loaded).items()
            if not isinstance(v, jax.ShapeDtypeStruct)
        }
    )
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    state = jax.jit(init, in_shardings=replicated, out_shardings=layout, donate_argnums=(1,))(
        init_key, partial
    )
    return state, layout


def export_policy(output, state, cfg, stats, info):
    """Save inference EMA only, excluding optimizers, private paths and source code."""
    target = output / f"step_{int(state.step):08d}"
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        folder = Path(temp).resolve() / "weights"
        folder.mkdir()
        with ocp.PyTreeCheckpointer() as ckpt:
            ckpt.save(folder / "params", {"params": state.ema_params.to_pure_dict()})
        (folder / "model_config.json").write_text(
            json.dumps(dataclasses.asdict(cfg.model), indent=2)
        )
        shutil.copyfile(stats, folder / "norm_stats.json")
        info = {
            **info,
            "step": int(state.step),
            "ema_decay": cfg.ema_decay,
            "la_weight": cfg.la_loss_weight,
            "stats_sha256": digest(stats),
        }
        (folder / "run.json").write_text(json.dumps(info, indent=2, allow_nan=False))
        folder.rename(target)


def run(a):
    baseline = a.projection == "none"
    cfg = recipe(a.projection, a.la_weight)
    n = jax.device_count()
    if jax.process_count() != 1 or 64 % n:
        raise ValueError("Use a single host with a device count dividing the global microbatch 64")
    if not a.resume and not (a.foundation / "params").is_dir():
        raise FileNotFoundError("Pass the local OpenPI foundation directory containing params/")
    stats = a.prepared / "norm_stats.json"
    tokenizer = LocalTokenizer(a.tokenizer)
    data = Dataset(
        a.manifest,
        read_stats(stats),
        tokenizer,
        None if baseline else a.prepared / "labels",
        identity=json.loads((a.prepared / "data.json").read_text()),
    )
    if len(data) < cfg.batch_size:
        raise ValueError("Need at least 128 complete windows for sampling without replacement")
    if not baseline and data.teacher["tier"] == "smoke":
        raise ValueError("Use a trained teacher for SFT")
    mesh = sharding.make_mesh(n)
    ds = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    loader = None
    if not a.resume:
        src = str((a.foundation / "params").resolve())
        loader = (
            weight_loaders.CheckpointWeightLoader(src)
            if baseline
            else LatentBaseWeightLoader(src, a.projection)
        )
    train_key, init_key = jax.random.split(jax.random.key(42))
    a.output.mkdir(parents=True, exist_ok=False)
    info = {
        "projection": a.projection,
        "teacher": data.teacher,
        "manifest_sha256": digest(a.manifest),
        "stats_sha256": digest(stats),
        "devices": n,
        "batch": 128,
        "microbatch": 64,
        "seed": 42,
        "prompt": data.prompt,
        "tokenizer_sha256": digest(a.tokenizer),
        "la_weight": a.la_weight,
        "decay_steps": a.decay_steps,
        "model": dataclasses.asdict(cfg.model),
        "recipe": "p2-fsdp-1",
    }
    if a.platform is not None:
        info["platform"] = a.platform
    if not baseline:
        info["label_index_sha256"] = digest(a.prepared / "labels" / "index.json")
    if (a.prepared / "data.json").exists():
        info["data_sha256"] = digest(a.prepared / "data.json")
    state, layout = initialize(
        cfg, init_key, mesh, loader, resume=a.resume, contract=info, decay_steps=a.decay_steps
    )
    if a.record_initialization:
        from .initialization import initialization_signature

        receipt = initialization_signature(state.params, a.projection)
        (a.output / "initialization.json").write_text(json.dumps(receipt, indent=2, sort_keys=True))
    update = compile_train_step(
        cfg, train_key, layout, ds, micro_batch=64, fused=True, baseline=baseline
    )
    if int(state.step) >= a.steps:
        raise ValueError("Use a target update beyond the restored step")
    (a.output / "recipe.json").write_text(json.dumps(info, indent=2))
    for i in range(int(state.step), a.steps):
        batch = make_batch(data, i)
        with sharding.set_mesh(mesh):
            state, metrics = update(state, batch)
        if i == 0 or (i + 1) % 10 == 0 or (i + 1) == a.steps:
            row = {k: float(v) for k, v in metrics.items()}
            if not all(np.isfinite(v) for v in row.values()):
                raise FloatingPointError(row)
            print(json.dumps(dict(step=i + 1, **row)), flush=True)
        if (i + 1) % a.save_every == 0 or i + 1 == a.steps:
            export_policy(a.output, state, cfg, stats, info)
            if a.save_training_state:
                save_training(a.output / "training_state", state, info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    start = parser.add_mutually_exclusive_group(required=True)
    start.add_argument("--foundation", type=Path, help="Local OpenPI directory containing params/")
    start.add_argument(
        "--resume", type=Path, help="Explicit update directory under training_state/"
    )
    parser.add_argument("--platform", choices=("yam", "piper"), help="Save the gripper convention with the policy")
    parser.add_argument("--save-training-state", action="store_true")
    parser.add_argument(
        "--record-initialization",
        action="store_true",
        help="Compare common weights and projection copies across fresh LA runs",
    )
    parser.add_argument("--decay-steps", type=int, choices=[6000, 20000], default=20000)
    for key in ("manifest", "prepared", "tokenizer", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--projection", choices=("none", "shared", "independent"), required=True)
    parser.add_argument("--la-weight", type=float, required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--save-every", type=int, default=3000)
    a = parser.parse_args()
    if a.record_initialization and (a.resume or a.projection == "none"):
        parser.error("Step-zero receipts require a fresh LA run")
    if min(a.steps, a.save_every) < 1:
        parser.error("Use positive update and save counts")
    run(a)


if __name__ == "__main__":
    main()
