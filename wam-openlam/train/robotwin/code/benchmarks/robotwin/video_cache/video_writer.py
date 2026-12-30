"""One GPU per torchrun worker. Publish complete episodes and verify receipts on resume."""
import argparse
import datetime
import fcntl
import itertools
import json
import os
from pathlib import Path
import sys
from collections import Counter

from inputs import CAMS, FOUNDATION, VIDEO_SHAPE, VideoInputs, groups, window_indices, stamp
from cache_io import digest, file_hash, write_json

BATCH = 512


def batches(iterator):
    iterator = iter(iterator)
    while chunk := list(itertools.islice(iterator, BATCH)):
        yield chunk


def plan_jobs(dataset, kind, episodes):
    jobs = []
    for key, views in sorted(episodes.items()):
        length = next(iter(views.values()))["length"]
        record = dict(variant=key[0], episode_id=key[1], length=length)
        jobs.append((digest(record), length - 1, record, key, views))
    return jobs


def shards(jobs, world):
    bins = [[] for _ in range(world)]
    loads = [0] * world
    for job in sorted(jobs, key=lambda x: (-x[1], x[0])):
        k = min(range(world), key=loads.__getitem__)
        bins[k].append(job)
        loads[k] += job[1]
    return bins


def load_video(device):
    import torch
    from safetensors import safe_open
    from openwam.model.video_backbone.wan.models.vae import WanVideoVAE38
    prefix = "video_backbone.vae."
    with safe_open(str(FOUNDATION), framework="pt", device="cpu") as f:
        weights = {k[len(prefix):]: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
    vae = WanVideoVAE38()
    vae.load_state_dict(weights, strict=True, assign=True)
    return vae.eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16)


def verify_array(path, receipt, shape, dtype):
    import numpy as np
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if data.shape != shape or data.dtype != dtype or file_hash(path) != receipt["sha256"]:
        raise ValueError(f"Cached array verification failed: {path}")


def run(dataset, kind):
    import numpy as np
    import torch
    from data_rt import raw_path
    rank, local, world = (int(os.environ[x]) for x in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    if world != int(os.environ["ROBOTWIN_NODES"])*int(os.environ["ROBOTWIN_GPUS_PER_NODE"]) or not 0 <= local < torch.cuda.device_count():
        raise ValueError("Expected the configured Jihe worker count and valid LOCAL_RANK")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    if dataset == "robotwin_clean":
        import cv2
        cv2.setNumThreads(torch.get_num_threads())
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    plan = Path(os.environ["ROBOTWIN_PLAN"])
    episodes = groups(dataset, plan)
    jobs = plan_jobs(dataset, kind, episodes)
    mine = shards(jobs, world)[rank]
    out = Path(os.environ["LATENT_OUTPUT_ROOT"]) / dataset / kind
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / f"rank-{rank}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    meta = make_contract(dataset, kind, plan)
    signature = digest(meta)
    with (out / "manifest.lock").open("a") as m:
        fcntl.flock(m, fcntl.LOCK_EX)
        manifest = out / "manifest.json"
        if manifest.exists() and json.loads(manifest.read_text()) != meta:
            raise ValueError(f"Different extraction configuration at {out}")
        if not manifest.exists():
            write_json(manifest, meta)
    if rank == 0:
        (out / "_SUCCESS.json").unlink(missing_ok=True)
    video = VideoInputs(dataset)
    shape, dtype, output_group = VIDEO_SHAPE, np.uint16, "windows"
    active = {}
    stats = Counter()

    def items():
        for id_, count, record, key, views in mine:
            selected = [views[c] for c in CAMS[dataset][:3]]
            local_sources = [stamp(raw_path(row)) for row in selected]
            receipt = out / "receipts" / id_[:2] / (id_ + ".json")
            target = out / output_group / id_[:2] / (id_ + ".npy")
            expected = dict(record=record, shape=[count,*shape], contract_sha256=signature,
                            source=[[r["path"], r["source_stat"]["size"], r["source_stat"]["mtime_ns"]] for r in selected])
            if receipt.is_file():
                saved = json.loads(receipt.read_text())
                if any(saved.get(k) != v for k,v in expected.items()):
                    raise ValueError(f"Incompatible receipt: {receipt}")
                verify_array(target, saved, (count,*shape), dtype)
                stats["resumed"] += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_suffix(".partial.npy")
            array = np.lib.format.open_memmap(part, mode="w+", dtype=dtype, shape=(count, *shape))
            active[id_] = (array, part, target, receipt, expected, local_sources)
            frames = video.canvases(key, views)
            for i in range(count):
                yield id_, i, [frames[j] for j in window_indices(i, len(frames), dataset)]

    model = None
    limit = int(os.environ.get("VIDEO_FORWARD_BATCH", BATCH))
    if not 1 <= limit <= BATCH:
        raise ValueError("VIDEO_FORWARD_BATCH must be in 1..512")
    def encode(chunk):
        from video_pixels import vae_input
        pixels = vae_input(chunk, int(os.environ["ROBOTWIN_JITTER_EPOCH"]), device)
        z = model.batch_encode(pixels, device=device).to(torch.bfloat16)
        if not torch.isfinite(z).all():
            raise ValueError("Nonfinite video latents")
        return z.contiguous().cpu().view(torch.uint16).numpy()

    with torch.inference_mode():
        for batch in batches(items()):
            if model is None:
                model = load_video(device)
            stats["batches"] += 1
            i = 0
            while i < len(batch):
                block = batch[i:i+limit]
                try:
                    encoded = encode(block)
                except torch.OutOfMemoryError:
                    if len(block) < 2:
                        raise
                    encoded = None
                if encoded is None:
                    model.model.clear_cache()
                    torch.cuda.empty_cache()
                    limit = len(block)//2
                    print(json.dumps(dict(rank=rank, event="vae_oom_retry", forward_batch=limit)), flush=True)
                    continue
                if encoded.shape != (len(block), *shape) or encoded.dtype != dtype:
                    raise ValueError("Encoder output layout differs from cache contract")
                for (id_, offset, _), value in zip(block, encoded):
                    array, part, target, receipt, expected, local_sources = active[id_]
                    array[offset] = value
                    if offset + 1 == len(array):
                        if [stamp(s[0]) for s in local_sources] != local_sources:
                            raise ValueError("Source changed during extraction")
                        array.flush()
                        part.replace(target)
                        write_json(receipt, dict(**expected, path=str(target), sha256=file_hash(target)))
                        del active[id_]
                        stats["generated"] += 1
                i += len(block)
                stats["forward_calls"] += 1
            if stats["batches"] == 1 or stats["batches"] % 20 == 0:
                print(json.dumps(dict(rank=rank, batch=len(batch), forward_limit=limit, **stats)), flush=True)
    completed = sum(stats[k] for k in ("reused", "resumed", "generated"))
    if active or completed != len(mine):
        raise RuntimeError(f"Rank {rank} incomplete: {completed}/{len(mine)}")
    # Gather completed shard counts only after all local VAE work finishes.
    import torch.distributed as dist
    dist.init_process_group("gloo", timeout=datetime.timedelta(hours=12))
    reports = [None] * world
    dist.all_gather_object(reports, dict(rank=rank, records=completed, contract=signature, **stats))
    if any(r["contract"] != signature for r in reports) or sum(r["records"] for r in reports) != len(jobs):
        raise ValueError("Distributed cache coverage or worker contract mismatch")
    if rank == 0:
        write_json(out / "_SUCCESS.json", dict(records=len(jobs), samples=sum(j[1] for j in jobs),
                   contract_sha256=signature, ranks=reports,
                   producer={name: file_hash(Path(__file__).with_name(name)) for name in
                             ("video_writer.py", "video_pixels.py", "video_rt.py")}))
    dist.barrier()
    dist.destroy_process_group()
    lock.close()

