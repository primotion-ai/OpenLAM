"""Size the per-GPU cached SFT input queue on the allocated node."""
import math
import os

from latent_resources import _quota


def cpu_share():
    ranks = int(os.environ.get("LOCAL_WORLD_SIZE", 8))
    local = int(os.environ.get("LOCAL_RANK", 0))
    allowed = os.sched_getaffinity(0)
    parent = os.sched_getaffinity(os.getppid())
    node_mask = parent if allowed < parent else allowed
    quota = _quota()
    cpus = len(node_mask) if quota is None else min(len(node_mask), math.ceil(quota))
    return min(len(allowed), max(1, cpus // ranks + (local < cpus % ranks)))


def prep_workers():
    workers = int(os.environ.get("ROBOTWIN_PREP_WORKERS", cpu_share()))
    if workers < 1:
        raise ValueError("ROBOTWIN_PREP_WORKERS must be positive")
    return workers


def loader_settings(batch_size):
    local_ranks = int(os.environ.get("LOCAL_WORLD_SIZE", 8))
    share = cpu_share()
    workers = int(os.environ.get("ROBOTWIN_SFT_WORKERS_PER_GPU", share))
    depth = int(os.environ.get("ROBOTWIN_PREFETCH_FACTOR", 2))
    if workers < 0 or depth < 1:
        raise ValueError("Expected nonnegative SFT workers and positive prefetch factor")

    # Each example carries ~2.8 MiB of tensors (mainly float32 LA and BF16
    # video). Include collation overhead and reserve space for in-flight copies.
    fs = os.statvfs("/dev/shm")
    free = fs.f_bavail * fs.f_frsize
    batch_bytes = batch_size * 3 * 1024**2
    slots = max(0, int(0.75 * free) // (local_ranks * batch_bytes) - 2)
    if workers and workers * depth > slots:
        if "ROBOTWIN_PREFETCH_FACTOR" not in os.environ:
            depth = max(1, min(depth, slots // workers))
        if "ROBOTWIN_SFT_WORKERS_PER_GPU" not in os.environ:
            workers = min(workers, slots // depth)
        if workers * depth > slots:
            print(f"[RoboTwin loader] explicit queue {workers * depth} exceeds estimated "
                  f"/dev/shm budget {slots} batches per rank", flush=True)
    print(f"[RoboTwin loader] local_rank={os.environ.get('LOCAL_RANK', '0')} "
          f"cpu_share={share} workers={workers} prefetch_factor={depth if workers else 0} "
          f"queue_batches={workers * depth} shm_free_gib={free / 1024**3:.1f}", flush=True)
    return workers, depth if workers else None
