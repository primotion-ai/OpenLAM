"""One cached-input ZeRO2 loop extracted from the historical OpenWAM post-training runs.

No cache generation, implicit teacher loading, W&B login or automatic queueing.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import math
import os
import random
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from lam_scaling.storage import checkpoint_directory

from ..configuration import OpenWAMRecipe, _parse, validate
from ..inputs import activate_dependency, file_digest, inspect_inputs, source_identity
from ..registration import build_model
from .checkpoint import check_identity, recover, restore, save, write_json


def finish_step(step, end, runtime, save_state, validate):
    if step % runtime.save_every == 0 or step == end:
        save_state(step)
    if validate is not None and (step % runtime.eval_every == 0 or step == end):
        validate(step)


def validation_complete(path, step, identity_digest):
    if not path.is_file():
        return False
    result = json.loads(path.read_text())
    return result.get("step") == step and result.get("identity") == identity_digest


def learning_rate(step, total, warmup, peak, floor, initial=0.0):
    """Use explicit first-update LR when positive; zero preserves historical recipes."""
    if step <= warmup:
        if initial > 0:
            return initial + (peak - initial) * (step - 1) / max(1, warmup - 1)
        return peak * step / max(1, warmup)
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * progress))


def ds_config(runtime):
    """One explicit batch contract; no rank/world-size inference from old filenames."""
    config = {
        "train_batch_size": runtime.global_batch,
        "train_micro_batch_size_per_gpu": runtime.micro_batch_per_device,
        "gradient_accumulation_steps": runtime.gradient_accumulation_steps,
        "gradient_clipping": 1.0,
        "bf16": {"enabled": True},
        "zero_optimization": {
            "stage": 2,
            "overlap_comm": False,
            "contiguous_gradients": True,
            "reduce_bucket_size": 50000000,
            "allgather_bucket_size": 50000000,
        },
        "communication_data_type": "fp32",
        "zero_allow_untested_optimizer": True,
        "steps_per_print": 1000000,
        "wall_clock_breakdown": False,
    }

    if runtime.speed_profile != "off":
        from openwam.train.utils.runtime_tuning import apply_deepspeed_runtime_settings

        config["zero_optimization"].pop("overlap_comm")
        apply_deepspeed_runtime_settings(config)
    return config


class LossRoot(torch.nn.Module):
    """A common trainable root, retaining historical model.* checkpoint keys."""

    def __init__(self, model, config):
        super().__init__()
        self.model = model
        self.config = config

    def forward(self, **inputs):
        weights = self.config.objective
        kw = {"lambda_action": weights.action}
        if self.config.model.architecture in {"native_video_action", "video_la_action"}:
            kw["lambda_video"] = weights.video
        if self.config.teacher is not None:
            kw["lambda_la"] = weights.la
        from ..objectives.diagnostics import mask_statistics

        result = self.model.compute_loss(**inputs, **kw)
        return {**result, **mask_statistics(self.model, self.config, inputs)}

    def train(self, training=True):
        # The pinned upstream has owner aliases; visit modules once rather than recurse through aliases.
        for module in self.modules():
            module.training = training
        video = getattr(self.model, "video_backbone", None)
        for name in ("vae", "text_encoder", "video_encoder"):
            frozen = getattr(video, name, None)
            if frozen is not None:
                for module in frozen.modules():
                    module.training = False
        return self


def run(config, output, resume=False, stop_after=None):
    """Execute only under the adapter's explicit torchrun invocation."""
    import fcntl
    if int(os.environ["RANK"]) == 0:
        with (output / ".trainer.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return _run(config, output, resume, stop_after)
    return _run(config, output, resume, stop_after)


def _run(config, output, resume, stop_after):
    from ..adapter import validate_launch

    validate_launch(config, inspect_inputs(config), output, stop_after)
    activate_dependency(config)
    import deepspeed

    from ..data.batch import collate_cached, training_inputs
    from ..data.legacy_cache import build_dataset
    from ..data.sampling import EpochBatches, OfficialEpochBatches

    rank = int(os.environ["RANK"])
    local = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    r = config.runtime
    if world != r.device_count:
        raise ValueError("Actual world size differs from recipe")
    from openwam.train.utils.runtime_tuning import bind_to_gpu_numa_node, maybe_freeze_gc

    bind_to_gpu_numa_node()
    torch.set_num_threads(4)
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=60), device_id=device)
    torch.manual_seed(r.seed)
    np.random.seed(r.seed)
    random.seed(r.seed)
    train = build_dataset(config)
    val = build_dataset(config, "val") if r.eval_every else None
    if val is not None and {(x["repo"], x["episode"]) for x in train.rows} & {
        (x["repo"], x["episode"]) for x in val.rows
    }:
        raise ValueError("Train/val physical overlap")
    root = checkpoint_directory("posttraining", config.name, output.name, backbone="openwam")
    identity = {
        "recipe": dataclasses.asdict(config),
        "source_sha256": source_identity(config),
        "cache_signature": train.signature,
        "input_contract": inspect_inputs(config)["checks"],
    }
    # Bind actual foundation bytes once at launch, not during CPU inspect.
    base = Path(config.assets.foundation)
    identity["foundation_files"] = {
        p.name: file_digest(p) for p in sorted(base.glob("*.safetensors"))
    }
    identity["foundation_config"] = file_digest(base / "config.yaml")
    if not identity["foundation_files"]:
        raise ValueError("No foundation weights found")
    selection = [None, None]
    if rank == 0:
        if resume:
            previous = json.loads((output / "contract.json").read_text())
            if previous["checkpoint_directory"] != str(root):
                raise ValueError("Unexpected checkpoint directory")
            check_identity(previous["identity"], identity)
            selection[:] = recover(root, identity)
        if not resume:
            root.mkdir(parents=True, exist_ok=False)
        write_json(
            output / "contract.json",
            {
                "recipe": dataclasses.asdict(config),
                "checkpoint_directory": str(root),
                "identity": identity,
            },
        )
    dist.broadcast_object_list(selection, src=0)

    def log(stage, **kw):
        if rank == 0:
            row = {
                "time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "stage": stage,
                **kw,
            }
            with (output / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            write_json(output / "status.json", row)
            print(json.dumps(row), flush=True)

    log("loading_foundation")
    model = build_model(config)
    if hasattr(model, "set_dtype_device"):
        model.set_dtype_device(torch.bfloat16, device)
    else:
        model.to(device=device, dtype=torch.bfloat16)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params, lr=r.lr, betas=(0.9, 0.95), weight_decay=0.01, foreach=False
    )
    engine, _, _, _ = deepspeed.initialize(
        model=LossRoot(model, config),
        optimizer=optimizer,
        model_parameters=params,
        config=ds_config(r),
        dist_init_required=False,
    )
    if resume and selection[0]:
        start = restore(engine, root, identity, rank, tag=selection[0])
        if selection[1] != identity["source_sha256"]:
            log("source_migration", step=start, previous=selection[1], current=identity["source_sha256"])
    elif config.assets.resume_parent:
        from .resume_parent import restore_parent

        start = restore_parent(engine, config.assets.resume_parent, identity, rank)
        log("parent_restored", step=start, receipt=config.assets.resume_parent)
    else:
        start = 0
    if start == 0 and not config.assets.resume_parent:
        torch.manual_seed(4242 + rank)
        torch.cuda.manual_seed(4242 + rank)
    end = min(r.training_steps, stop_after) if stop_after else r.training_steps
    if end < start:
        raise ValueError("Stop boundary must exceed restored optimizer step")
    sampler = OfficialEpochBatches if config.data.sampler == "official_epoch" else EpochBatches
    loader = torch.utils.data.DataLoader(
        train,
        batch_sampler=sampler(
            len(train), start, end, r.global_batch, r.micro_batch_per_device, rank, world, r.seed
        ),
        collate_fn=partial(collate_cached, context_padding_multiple=r.context_padding_multiple),
        num_workers=r.workers,
        pin_memory=True,
        generator=torch.Generator().manual_seed(111 + rank),
        **(
            {"multiprocessing_context": "spawn", "persistent_workers": True, "prefetch_factor": 2}
            if r.workers
            else {}
        ),
    )
    iterator = iter(loader) if start < end else None
    names = (
        ["loss"]
        + (
            ["loss_video"]
            if config.model.architecture in {"native_video_action", "video_la_action"}
            else []
        )
        + ["loss_action"]
        + (["loss_la"] if config.teacher else [])
    )

    loss_names = list(names)
    names += [
        f"valid/{name[5:]}/{stat}"
        for name in loss_names[1:]
        for stat in ("count_mean", "denominator_mean")
    ]

    def values(result):
        return torch.stack([result[key].detach().float() for key in names])

    def metrics(vector):
        result = dict(zip(names, vector.tolist()))
        for name in loss_names[1:]:
            stream = name[5:]
            raw = result.pop(name)
            weight = getattr(config.objective, stream)
            result[f"loss/{stream}/raw"] = raw
            result[f"loss/{stream}/weight"] = weight
            result[f"loss/{stream}/weighted"] = raw * weight
        return result

    validation_dir = output / "validation"
    if rank == 0:
        validation_dir.mkdir(exist_ok=True)
    identity_digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    prepare_batch = partial(training_inputs, device=device, architecture=config.model.architecture,
                            use_gradient_checkpointing=r.gradient_checkpointing_layers != 0)

    def evaluate(step):
        engine.eval()
        tot = torch.zeros(len(names) + 1, device=device)
        ids = np.random.default_rng(20261029).choice(len(val), r.eval_samples, replace=False)[
            rank::world
        ]
        with torch.random.fork_rng(devices=[local]), torch.no_grad():
            torch.manual_seed(12345 + rank)
            torch.cuda.manual_seed(12345 + rank)
            for j in range(0, len(ids), r.micro_batch_per_device):
                batch = collate_cached(
                    [val[int(i)] for i in ids[j : j + r.micro_batch_per_device]],
                    context_padding_multiple=r.context_padding_multiple,
                )
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    result = engine(**prepare_batch(batch))
                n = batch["actions"].shape[0]
                tot[:-1] += n * values(result)
                tot[-1] += n
        dist.all_reduce(tot)
        if not torch.isfinite(tot).all():
            raise FloatingPointError("Nonfinite validation")
        result = dict(step=step, samples=int(tot[-1]), **metrics(tot[:-1] / tot[-1]))
        if rank == 0:
            write_json(validation_dir / f"step_{step:06d}.json", dict(identity=identity_digest, **result))
        log("eval", **result)
        engine.train()

    log(
        "model_ready",
        trainable_parameters=sum(p.numel() for p in params),
        global_batch=r.global_batch,
        start_step=start,
    )
    if val is not None:
        done = [False]
        receipt = validation_dir / f"step_{start:06d}.json"
        if rank == 0 and resume:
            done[0] = validation_complete(receipt, start, identity_digest)
        dist.broadcast_object_list(done, src=0)
        if not done[0]:
            evaluate(start)
    engine.train()
    def save_state(step):
        checkpoint = save(engine, root, step, identity, rank)
        log("saved", step=step, checkpoint=str(checkpoint))

    for step in range(start, end):
        begin = time.monotonic()
        lr = learning_rate(
            step + 1, r.lr_decay_steps or r.training_steps, r.warmup, r.lr, r.min_lr, r.initial_lr
        )
        for group in engine.optimizer.param_groups:
            group["lr"] = lr
        total = torch.zeros(len(names), device=device)
        for _ in range(r.gradient_accumulation_steps):
            inputs = prepare_batch(next(iterator))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = engine(**inputs)
            vector = values(result)
            if not torch.isfinite(vector).all():
                raise FloatingPointError("Nonfinite training loss")
            engine.backward(result["loss"])
            engine.step()
            total += vector / r.gradient_accumulation_steps
        if engine.global_steps != step + 1:
            raise RuntimeError("Optimizer update counter drift")
        grad = float(engine.get_global_grad_norm())
        if not math.isfinite(grad):
            raise FloatingPointError("Nonfinite gradient")
        dist.all_reduce(total)
        total /= world
        log(
            "train",
            step=step + 1,
            lr=lr,
            grad_norm=grad,
            seconds=time.monotonic() - begin,
            sampled_windows=(step + 1) * r.global_batch,
            peak_memory_gib=torch.cuda.max_memory_allocated(device) / (1024**3),
            **metrics(total),
        )
        maybe_freeze_gc(step + 1)
        finish_step(step + 1, end, r, save_state, evaluate if val is not None else None)
    status = "complete" if end == r.training_steps else "acceptance_steps_complete"
    log(status, step=end)
    if rank == 0 and status == "complete":
        write_json(
            output / "_SUCCESS",
            {
                "step": end,
                "checkpoint_directory": str(root),
                "identity_sha256": hashlib.sha256(
                    json.dumps(identity, sort_keys=True).encode()
                ).hexdigest(),
            },
        )
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args()
    config = validate(_parse(json.loads(args.recipe.read_text()), OpenWAMRecipe, "recipe"))
    run(config, args.output, args.resume, args.stop_after)


if __name__ == "__main__":
    main()
