"""Train the V5 frame-pair objective with full-state DCP continuation."""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.nn import functional as F

from .data.mixture import PairStream, SEED, read_pool, schedule
from .export import digest
from .inference import TIERS, build
from .models.blocks import SpatialBlock, SpatioTemporalBlock


def learning_rate(step: int) -> float:
    if step < 1:
        raise ValueError("Steps start at one")
    return 5e-6 if step > 2000 else 1e-5 * min(1.0, step / 125)


def objective(output: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Average KL over slots, summing over each slot's latent dimension."""
    mse = F.mse_loss(output["prediction"].float(), output["target"].float())
    mu = output["posterior_mean"].float()
    lv = output["posterior_logvar"].float()
    kl = (0.5 * mu.square().sum(-1).mean(-1)
          + 0.5 * (torch.expm1(lv) - lv).sum(-1).mean(-1)).mean()
    return mse + 0.0002 * kl, mse, kl


def initialize(module, device):
    direct = list(module.parameters(recurse=False)) + list(module.buffers(recurse=False))
    if any(t.is_meta for t in direct):
        module.to_empty(device=device, recurse=False)
        if hasattr(module, "reset_parameters"):
            module.reset_parameters()
        if "action_latent" in module._parameters:
            torch.nn.init.uniform_(module.action_latent, -1, 1)


def save(directory, model, optimizer, step, contract, rank):
    path = directory / f"step_{step:08d}"
    temp = directory / (path.name + ".incomplete")
    if path.exists() or temp.exists():
        raise FileExistsError(path)
    dist.barrier()
    if rank == 0:
        temp.mkdir(parents=True)
    dist.barrier()
    params, opt = get_state_dict(model, optimizer)
    dcp.save({"model": params, "optimizer": opt}, checkpoint_id=temp / "shards")
    torch.save({"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()},
               temp / f"runtime_rank_{rank}.pt")
    dist.barrier()
    if rank == 0:
        meta = dict(total_step=step, contract=contract)
        (temp / "metadata.json").write_text(json.dumps(meta, indent=2))
    dist.barrier()
    files = sorted(p for p in temp.rglob("*") if p.is_file())
    records = [{"path": p.relative_to(temp).as_posix(), "sha256": digest(p),
                "bytes": p.stat().st_size} for p in files[rank::dist.get_world_size()]]
    gathered = [None] * dist.get_world_size() if rank == 0 else None
    dist.gather_object(records, gathered, dst=0)
    if rank == 0:
        manifest = sorted((r for block in gathered for r in block), key=lambda r: r["path"])
        if len(manifest) != len(files):
            raise RuntimeError("Incomplete distributed write")
        (temp / "files.json").write_text(json.dumps(manifest, indent=2))
        (temp / "_SUCCESS").write_text("complete\n")
        temp.rename(path)
    dist.barrier()


def restore(path, contract, model, optimizer, rank):
    meta = json.loads((path / "metadata.json").read_bytes())
    if meta["contract"] != contract or not (path / "_SUCCESS").is_file():
        raise ValueError("Resume requires a committed checkpoint with the same training contract")
    manifests = json.loads((path / "files.json").read_bytes())
    for item in manifests[rank::dist.get_world_size()]:
        if digest(path / item["path"]) != item["sha256"]:
            raise ValueError(item["path"])
    dist.barrier()
    params, opt = get_state_dict(model, optimizer)
    dcp.load({"model": params, "optimizer": opt}, checkpoint_id=path / "shards")
    set_state_dict(model, optimizer, model_state_dict=params, optim_state_dict=opt)
    rng = torch.load(path / f"runtime_rank_{rank}.pt", weights_only=True, map_location="cpu")
    torch.set_rng_state(rng["torch"])
    torch.cuda.set_rng_state(rng["cuda"])
    return meta["total_step"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tier", choices=TIERS, required=True)
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--mix", type=Path)
    p.add_argument("--fraction", type=int, choices=[25, 50, 75, 100], default=100)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--until", type=int)
    p.add_argument("--batch", type=int, default=1440)
    p.add_argument("--micro", type=int, default=30)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--save-every", type=int, default=1000)
    a = p.parse_args()
    stop = a.steps if a.until is None else a.until
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    if (not 0 < stop <= a.steps or min(a.micro, a.batch, a.save_every) <= 0
            or a.batch % (world * a.micro)):
        raise ValueError("Invalid budget or microbatch layout")
    torch.manual_seed(SEED)
    rows = read_pool(a.pool)
    if a.mix:
        weights = json.loads(a.mix.read_bytes())
        order = schedule(rows, weights, a.batch * a.steps, a.fraction)
    else:
        from .data.mixture import registered_schedule
        order, weights = registered_schedule(rows, a.batch * a.steps, a.fraction)
    with torch.device("meta"):
        core = build(a.tier)
    import hashlib
    contract = dict(order_sha256=hashlib.sha256(memoryview(order)).hexdigest(), tier=a.tier, model=asdict(core.config.model),
                    parameters=sum(t.numel() for t in core.parameters()),
                    pool_sha256=digest(a.pool), mix=weights, fraction=a.fraction,
                    seed=SEED, global_batch=a.batch, world_size=world, steps=a.steps, micro=a.micro)
    model = FSDP(core, device_id=device, param_init_fn=partial(initialize, device=device),
                 auto_wrap_policy=partial(transformer_auto_wrap_policy,
                                          transformer_layer_cls={SpatialBlock, SpatioTemporalBlock}),
                 mixed_precision=MixedPrecision(param_dtype=torch.bfloat16,
                                                reduce_dtype=torch.float32,
                                                buffer_dtype=torch.float32),
                 use_orig_params=True, sync_module_states=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.0001, foreach=False)
    start = restore(a.resume, contract, model, optimizer, rank) if a.resume else 0
    if start >= stop:
        raise ValueError("Resume step must precede requested stopping step")
    stream = PairStream(rows, order, rank, world, start * a.batch)
    batches = iter(torch.utils.data.DataLoader(
        stream, batch_size=a.micro, num_workers=a.workers, pin_memory=True,
        generator=torch.Generator().manual_seed(SEED)))
    accum = a.batch // (world * a.micro)
    for step in range(start + 1, stop + 1):
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"] = learning_rate(step)
        metrics = torch.zeros(3, device=device)
        for _ in range(accum):
            pair = next(batches).to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                values = objective(model(pair))
            (values[0] / accum).backward()
            metrics += torch.stack(values).detach() / accum
        dist.all_reduce(metrics)
        norm = model.clip_grad_norm_(1.0)
        if not torch.isfinite(norm) or not torch.isfinite(metrics).all():
            raise FloatingPointError(step)
        optimizer.step()
        if rank == 0:
            print(json.dumps(dict(step=step, lr=learning_rate(step),
                                  loss_mse_kl=(metrics/world).tolist())), flush=True)
        if step == stop or step % a.save_every == 0:
            save(a.out, model, optimizer, step, contract, rank)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
