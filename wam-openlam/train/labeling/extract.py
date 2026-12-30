"""Bounded cross-record packing with episode-local transitions and resumable shards."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path

import numpy as np

from . import cache
from .inputs import N_SHARDS, VIEWS, digest, identity, key, locate, pairs, publish, read, source_stat

SOURCE = "eae09cfc4d32941b271ab92d7884527a41804d9360b3f6aa02210763e75e9b26"


def partitions(rows, bench):
    """Preserve the historical logical shards even on a single physical device."""
    n = N_SHARDS[bench]
    shards, loads = [[] for _ in range(n)], [0]*n
    for i, row in enumerate(sorted(rows, key=lambda r: (-r["length"], identity(r)))):
        index = i % n if bench == "vlabench" else min(range(n), key=loads.__getitem__)
        shards[index].append(row)
        loads[index] += row["length"] - 1
    return shards


def chunks(args, rows):
    """Read one chunk ahead per active camera. A decoder is never advanced concurrently."""
    rows = iter(rows)
    active = deque()
    with ThreadPoolExecutor(args.workers) as pool:
        def start():
            row = next(rows, None)
            if row is not None:
                path = locate(row, args.raw, args.repair_video)
                it = pairs(path, row, min(32, args.batch_size))
                active.append((row, it, pool.submit(next, it, None)))

        for _ in range(args.workers):
            start()
        while active:
            row, it, future = active.popleft()
            item = future.result()
            if item is None:
                start()
                continue
            active.append((row, it, pool.submit(next, it, None)))
            yield row, *item


def pack(stream, size):
    used, spans, batch = 0, [], None
    for row, start, x in stream:
        i = 0
        while i < len(x):
            if batch is None:
                batch = x.new_empty((size, *x.shape[1:]))
            n = min(size-used, len(x)-i)
            batch[used:used+n].copy_(x[i:i+n])
            spans.append((row, start+i, used, n))
            used += n
            i += n
            if used == size:
                yield batch, spans
                used, spans, batch = 0, [], None
    if used:
        yield batch[:used], spans


def scatter(batches, encode, save):
    pending = {}
    for x, spans in batches:
        output = encode(x)
        if (output.shape != (len(x), 7, 1024) or output.dtype != np.float32
                or not np.isfinite(output).all()):
            raise ValueError("Invalid posterior mean batch")
        for row, start, offset, n in spans:
            k = key(row)
            if k not in pending:
                pending[k] = (np.empty((row["length"]-1, 7, 1024), np.float32), 0)
            array, expected = pending[k]
            if start != expected:
                raise ValueError(f"Discontinuous transition indices: {k}")
            array[start:start+n] = output[offset:offset+n]
            if start+n == len(array):
                save(row, array)
                del pending[k]
            else:
                pending[k] = array, start+n
    if pending:
        raise ValueError("Incomplete teacher output")


class Teacher:
    def __init__(self, args):
        import torch
        from openlam.label import teacher_identity

        self.weights = args.weights
        self.identity = teacher_identity(self.weights)
        config = read(self.weights / "config.json")
        if (config.get("source_manifest_sha256") != SOURCE or self.identity["tier"] != "14B"
                or self.identity["step"] != 50000 or config.get("component") != "encoder"):
            raise ValueError("Use the released OpenLAM-14B-encoder (step 50000)")
        self.device = torch.device(args.device)
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        self.model = None

    def __call__(self, pairs):
        import torch
        from openlam.inference import encode_views, load_model
        if self.model is None:
            self.model = load_model(self.weights, self.device, encoder_only=True, check=True)
        with torch.inference_mode():
            return encode_views(self.model, pairs[:, None].to(self.device))[:, 0].cpu().numpy()


def contract(args, teacher):
    import torch
    import openlam
    package = Path(openlam.__file__).parent
    here = Path(__file__).parent
    files = [here/"inputs.py", here/"extract.py", package/"inference.py", package/"label.py",
             package/"models/blocks.py", package/"models/v5.py", package/"models/lam.py",
             package/"models/gaussian.py", package/"models/config.py"]
    if args.bench == "robotwin":
        files.append(here.parent/"robotwin/code/benchmarks/robotwin/video_cache/official_image_codec.py")
    return dict(schema="openlam_original_gap1_v1", producer="openlam-public-v1",
                checkpoint=str(teacher.weights), checkpoint_files_sha256=SOURCE,
                encoder_sha256=teacher.identity["sha256"], teacher_step=teacher.identity["step"],
                dataset=args.bench, cameras=VIEWS[args.bench], plan_sha256=digest(args.plan),
                gap=1, start_stride=1, representation="posterior_mean", tokens=7, width=1024,
                dtype="float32", torch_version=str(torch.__version__), device=teacher.device.type,
                batch_size=args.batch_size, decode_workers=args.workers, packing="cross_record_pairs_v1",
                preprocess="RGB/255,bicubic224,align_corners=False,antialias=True,clamp[0,1]",
                max_pairs=0, max_records_per_rank=0, code_sha256={p.name: digest(p) for p in files})


@contextmanager
def locked(path, *, wait=False):
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def extract(args, rows):
    rank, world = int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
    shards = partitions(rows, args.bench)
    if not 0 <= rank < world <= len(shards):
        raise ValueError(f"Use between 1 and {len(shards)} processes")
    teacher = Teacher(args)
    info = contract(args, teacher)
    root, signature = args.labels, identity(info)
    root.mkdir(parents=True, exist_ok=True)
    if (root/"_SUCCESS.json").exists():
        raise ValueError("Complete cache exists. Use verify or select a new output.")
    with locked(root/".init.lock", wait=True):
        if not (root/"contract.json").exists() and any(p.name != ".init.lock" for p in root.iterdir()):
            raise ValueError(f"Refusing to reuse an unrelated directory: {root}")
        publish(root/"contract.json", info)

    def save(row, value):
        if source_stat(locate(row, args.raw, args.repair_video)) != row["source_stat"]:
            raise ValueError(f"Source changed: {key(row)}")
        cache.write(root, row, signature, value)

    for i in range(rank, len(shards), world):
        with locked(root / f".shard_{i}.lock"):
            publish(root / f"contract_rank_{i}.json", info)
            pending = []
            for row in shards[i]:
                _, receipt = cache.paths(root, row)
                if receipt.exists():
                    if source_stat(locate(row, args.raw, args.repair_video)) != row["source_stat"]:
                        raise ValueError(f"Source changed: {key(row)}")
                    cache.load(root, row, signature)
                else:
                    pending.append(row)
            print(json.dumps(dict(shard=i, records=len(shards[i]), pending=len(pending))), flush=True)
            scatter(pack(chunks(args, pending), args.batch_size), teacher, save)
            publish(root / f"_RANK_{i}_SUCCESS.json", dict(rank=i, world_size=len(shards),
                    records=len(shards[i]), expected_rank_records=len(shards[i]),
                    plan_records=len(rows), contract_sha256=signature, smoke=False))
