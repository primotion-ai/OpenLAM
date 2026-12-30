"""Full OpenWAM policy SFT on native windows. Launch with torchrun and ZeRO-2."""

import argparse
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, DistributedSampler

from openlam.export import digest

from .batch import collate_cached, training_inputs
from .dataset import Dataset
from .normalization import SCHEMA
from wam_openlam.latent_action.objective import LatentObjective
from .profiles import PROFILES


def lr_at(step, spec):
    """One-indexed optimizer update, including the longer Wuji schedule."""
    if step < 1:
        raise ValueError("Start at optimizer update 1")
    peak = 1e-4
    if step <= spec.warmup:
        if spec.initial_lr:
            return spec.initial_lr + (peak - spec.initial_lr) * (step - 1) / max(1, spec.warmup - 1)
        return peak * step / max(1, spec.warmup)
    n = spec.schedule or spec.steps
    t = min(1.0, (step - spec.warmup) / max(1, n - spec.warmup))
    return peak * (0.01 + 0.495 * (1 + math.cos(math.pi * t)))


def engine_config(spec, world, micro):
    if min(world, micro) < 1 or spec.batch % (world * micro):
        raise ValueError(f"devices × per-device microbatch must divide {spec.batch}")
    return dict(
        train_batch_size=spec.batch,
        train_micro_batch_size_per_gpu=micro,
        gradient_accumulation_steps=spec.batch // (world * micro),
        gradient_clipping=1.0,
        bf16={"enabled": True},
        communication_data_type="fp32",
        steps_per_print=1000000,
        zero_allow_untested_optimizer=True,
        zero_optimization=dict(
            stage=2,
            overlap_comm=False,
            contiguous_gradients=True,
            reduce_bucket_size=50000000,
            allgather_bucket_size=50000000,
        ),
    )


class Loss(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.policy = model

    def forward(self, **inputs):
        return self.policy.compute_loss(lambda_video=1.0, lambda_action=1.0, **inputs)


def export_config(cfg, data, stats, step, world, micro, accum):
    spec = data.spec
    architecture = OmegaConf.to_container(cfg.model, resolve=True)
    source = architecture["video_backbone"]
    source["model_path"] = None
    if source.get("encoder"):
        source["encoder"]["model_path"] = None
    config = {
        "model": architecture,
        "profile": data.profile,
        "training": {
            "optimizer_updates": step,
            "microsteps": step * accum,
            "global_batch": spec.batch,
            "world_size": world,
            "batch_size": micro,
            "gradient_accumulation_steps": accum,
            "peak_lr": 1e-4,
            "warmup_steps": spec.warmup,
            "lr_schedule_total_optimizer_steps": spec.schedule or spec.steps,
            "manifest_sha256": digest(data.path),
            "seed": 42,
        },
    }
    if not data.baseline:
        config["la"] = dict(
            steps=32,
            tokens=32 * len(spec.cameras),
            cameras=list(spec.cameras),
            native_dim=spec.layout.dim // len(spec.cameras),
            expert_dim=4096,
            token_layout="per_view",
            loss_weight=0.1,
            prediction_type="velocity",
            normalization=SCHEMA,
            stats=stats,
            teacher=data.teacher,
            data_identity={"labels": data.signature},
            attention_mode=spec.attention_mode,
        )
    return OmegaConf.create(config)


def export_inputs(manifest_path, folder, config):
    from .wuji_actions import read_stats

    manifest = json.loads(manifest_path.read_text())
    prompt = manifest["formatted_prompt"]
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Missing training prompt")
    path = manifest_path.parent / "normalization.npz"
    if digest(path) != manifest["normalization_sha256"]:
        raise ValueError("Action statistics do not match training")
    stats = folder / "normalization_stats.json"
    with np.load(path, allow_pickle=False) as z:
        stats.write_text(
            json.dumps({key: z[key].tolist() for key in z.files}, allow_nan=False) + "\n"
        )
    read_stats(stats)
    info = {
        "weight_file": "model.safetensors",
        "profile": config.profile,
        "step": config.training.optimizer_updates,
        "cameras": list(PROFILES[config.profile].cameras),
        "teacher": config.la.teacher.tier if config.get("la") else "none",
        "formatted_prompt": prompt,
        "action_horizon": 32,
        "denoising_steps": 20,
        "stats_sha256": digest(stats),
    }
    (folder / "run.json").write_text(json.dumps(info, indent=2) + "\n")


def export(model, config, output, step, manifest):
    dest = output / f"update_{step:08d}"
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        folder = Path(tmp) / "policy"
        folder.mkdir()
        export_inputs(manifest, folder, config)
        OmegaConf.save(config, folder / "config.yaml")
        model.save_checkpoint(str(folder / "model.safetensors"))
        folder.rename(dest)


def batches(data, micro, workers, start=0):
    sampler = DistributedSampler(data, shuffle=True, seed=42, drop_last=True)
    loader = DataLoader(
        data,
        batch_size=micro,
        sampler=sampler,
        collate_fn=collate_cached,
        num_workers=workers,
        drop_last=True,
        pin_memory=True,
        persistent_workers=workers > 0,
    )
    if not len(loader):
        raise ValueError("Not enough samples for one global microbatch")
    epoch, skip = divmod(start, len(loader))
    while True:
        sampler.set_epoch(epoch)
        for i, batch in enumerate(loader):
            if i >= skip:
                yield batch
        epoch += 1
        skip = 0


def run(a):
    import deepspeed

    from .policy import attach, load

    spec = PROFILES[a.profile]
    steps = a.updates or spec.steps
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device("cuda", torch.cuda.current_device())
    deepspeed.init_distributed(dist_backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    params = engine_config(spec, world, a.micro_batch)
    accum = params["gradient_accumulation_steps"]
    data = Dataset(a.manifest, a.profile, baseline=a.baseline)
    if not data.baseline and data.teacher["tier"] == "smoke":
        raise ValueError("Use a trained teacher for SFT")
    if rank == 0:
        a.output.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    records = [data.stats() if rank == 0 and not a.baseline else None]
    dist.broadcast_object_list(records, src=0)
    stats = records[0]
    torch.manual_seed(42)
    model, cfg = load(a.foundation, a.profile, foundation=True, baseline=a.baseline, device=device)
    if not a.baseline:
        # Initialize the large branch directly on device. This keeps one parameter copy.
        with torch.device(device):
            attach(
                model,
                spec,
                LatentObjective("velocity", stats["mean"], stats["std"]),
                inference=False,
            )
        model.set_dtype_device(torch.bfloat16, device)
        model.init_training_schedulers(1000)
    model.train()
    model.freeze_modules(list(cfg.model.freeze))
    model.set_training_runtime(
        use_gradient_checkpointing=True,
        gradient_checkpointing_layers=24,
    )
    root = Loss(model)
    from .chunked_adamw import ChunkedAdamW

    opt = ChunkedAdamW(
        [p for p in root.parameters() if p.requires_grad],
        lr=1e-4,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.01,
        foreach=False,
        fused=False,
    )
    engine, _, _, _ = deepspeed.initialize(
        model=root, optimizer=opt, config=params, dist_init_required=False
    )
    arch = "native_video_action" if a.baseline else "video_la_action"
    stream = batches(data, a.micro_batch, a.workers)
    torch.manual_seed(42 + rank)
    for step in range(1, steps + 1):
        lr = lr_at(step, spec)
        for group in engine.optimizer.param_groups:
            group["lr"] = lr
        total = torch.zeros((), device=device)
        for _ in range(accum):
            inputs = training_inputs(next(stream), device, arch)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = engine(**inputs)
            loss = result["loss"]
            finite = torch.isfinite(loss.detach()).all().int()
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite:
                raise FloatingPointError(f"Nonfinite loss before update {step}")
            engine.backward(loss)
            engine.step()
            total += loss.detach().float() / accum
        if step == 1 or step % 10 == 0 or step == steps:
            dist.all_reduce(total)
            if rank == 0:
                print(
                    json.dumps(
                        dict(
                            update=step,
                            microsteps=step * accum,
                            global_batch=spec.batch,
                            loss=float(total / world),
                            lr=lr,
                        )
                    ),
                    flush=True,
                )
        if step == steps or step % a.save_every == 0:
            dist.barrier()
            if rank == 0:
                export(
                    model,
                    export_config(cfg, data, stats, step, world, a.micro_batch, accum),
                    a.output,
                    step,
                    data.path,
                )
            dist.barrier()
    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=PROFILES, required=True)
    for key in ("foundation", "output", "manifest"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--micro-batch", type=int, required=True)
    p.add_argument("--updates", type=int, help="Optional shorter run in optimizer updates")
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    if (
        a.workers < 0
        or a.save_every < 1
        or (a.updates is not None and not (1 <= a.updates <= PROFILES[a.profile].steps))
    ):
        p.error("Check workers, save interval and update count")
    run(a)


if __name__ == "__main__":
    main()
