"""Joint Wan training with seven-source windows and the frozen OpenLAM teacher."""
import argparse
import json
import math
import os
import time
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from openlam.inference import load_model
from .wan.backbone import VAE_FILENAME, load_vae
from .sft.plan import Plan, digest
from .sft.prefetch import decoded_windows
from .sft.runtime import encode, network
from .sft.updates import atomic_save, joint_inputs, mask_condition, restore, trained_heads


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--media", type=Path, required=True)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--wan", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--variant", choices=["main", "ablation-a"], default="main")
    p.add_argument("--until-step", type=int, default=3000)
    p.add_argument("--recipe", type=Path, default=Path(__file__).with_name("recipe.json"))
    a = p.parse_args()
    cfg = json.loads(a.recipe.read_bytes())
    cfg.pop("teacher_sha256", None)  # Older recipes included a fixed release identifier.
    cfg["latent_condition"] = a.variant == "main"
    world, micro = int(os.environ["WORLD_SIZE"]), cfg["micro_batch_size"]
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    if world * micro != cfg["global_batch"] or not 1 <= a.until_step <= cfg["steps"]:
        raise ValueError("Use the configured global batch and a valid stopping step")
    a.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    torch.manual_seed(cfg["seed"])
    contract = dict(config=cfg, catalog=digest(a.catalog), teacher=digest(a.teacher / "SHA256SUMS"),
                    vae=digest(a.wan / VAE_FILENAME), wan=digest(a.wan / "config.json"))
    saved = restore(a.resume) if a.resume else None
    if saved:
        saved["contract"]["config"].pop("teacher_sha256", None)
    if saved and saved["contract"] != contract:
        raise ValueError("Resume contract mismatch")
    start = saved["step"] if saved else 0
    if start >= a.until_step:
        raise ValueError("Invalid resume step")
    plan = Plan(a.catalog, cfg)
    if rank == 0:
        from openlam.inference import verify
        verify(a.teacher)
    dist.barrier()
    enc = load_model(a.teacher, device, encoder_only=True)
    teacher_name = "OpenLAM-" + json.loads((a.teacher / "config.json").read_bytes())["tier"]
    vae = load_vae(a.wan, device)
    core = network(a.wan, device)
    if saved:
        core.load_state_dict(saved["model"])
    model = DistributedDataParallel(core, device_ids=[local], find_unused_parameters=True,
                                    broadcast_buffers=False, gradient_as_bucket_view=True)
    opt = torch.optim.AdamW(core.parameters(), lr=cfg["lr"], betas=(0.9, 0.99),
                            weight_decay=0.01, foreach=False)
    if saved:
        opt.load_state_dict(saved["optimizer"])
        cpu_rng, gpu_rng = saved["rng"][rank]
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(gpu_rng, device)
        del saved
    workers = cfg["decode_workers"]
    windows = decoded_windows(plan, a.media, cfg["global_batch"], rank, world,
                              start + 1, a.until_step, False, cfg["prefetch_steps"], workers)
    with ExitStack() as files:
        files.callback(windows.close)
        log = files.enter_context((a.out / f"steps-{rank:02d}-{time.time_ns()}.jsonl").open("x", buffering=1))
        first = [next(windows) for _ in range(micro)]
        dist.barrier()
        for step in range(start + 1, a.until_step + 1):
            ts, begin, cpu = time.time(), time.monotonic(), time.process_time()
            batch = first if step == start + 1 else [next(windows) for _ in range(micro)]
            data_wait = time.monotonic() - begin
            inputs = []
            for row, rng, frames, control in batch:
                clean, z = encode(frames, enc, vae, device)
                u = torch.as_tensor(control, device=device)[None] if control is not None else None
                native = u is not None and rng.random() < cfg["native_probability"]
                dropout = rng.random() < cfg["dropout"]
                mask = mask_condition(cfg, native, dropout)
                inputs.append((clean, z, u, row["source"], native, mask, rng))
            opt.param_groups[0]["lr"] = cfg["lr"] * (1 + math.cos(math.pi * (step - 1) / cfg["steps"])) / 2
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(*joint_inputs(inputs, device), cfg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            reduced = loss.detach().float().clone()
            dist.all_reduce(reduced)
            value = reduced.item() / world
            duration = time.monotonic() - begin
            entry = dict(step=step, rank=rank, start_unix=ts, end_unix=time.time(),
                         step_s=duration, data_wait_s=data_wait, cpu_core_s=time.process_time()-cpu,
                         workers=workers, loss=value, lr=opt.param_groups[0]["lr"],
                         gpu_peak_gib=torch.cuda.max_memory_allocated(device) / 2**30)
            print(json.dumps(entry), file=log)
            if rank == 0:
                print(json.dumps(entry), flush=True)
            if step % cfg["save_every"] == 0 or step == a.until_step:
                states = [None] * world if rank == 0 else None
                dist.gather_object((torch.get_rng_state(), torch.cuda.get_rng_state(device)), states, dst=0)
                if rank == 0:
                    atomic_save(a.out / f"step_{step:08d}.pt", dict(
                        step=step, contract=contract, model=core.state_dict(),
                        optimizer=opt.state_dict(), rng=states, teacher=teacher_name,
                        native_heads=trained_heads(core.commands, opt),
                    ))
                    print(json.dumps({"saved_step":step, "path":str(a.out / f"step_{step:08d}.pt")}), flush=True)
                dist.barrier()

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
