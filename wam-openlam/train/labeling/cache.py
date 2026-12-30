"""Training-compatible receipts, completion barriers and LA statistics."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .inputs import N_SHARDS, VIEWS, digest, identity, key, publish, read


def paths(root, row):
    rid = identity(row)
    return (root / "posterior_mean" / rid[:2] / (rid + ".npy"),
            root / "receipts" / rid[:2] / (rid + ".json"))


def metadata(row, signature):
    n = row["length"] - 1
    return dict(record=row, contract_sha256=signature, shape=[n, 7, 1024], dtype="float32",
                pair_index=dict(first=0, last=n-1, gap=1))


def write(root, row, signature, array):
    path, receipt = paths(root, row)
    info = metadata(row, signature)
    if array.dtype != np.float32 or list(array.shape) != info["shape"] or not np.isfinite(array).all():
        raise ValueError(f"Invalid teacher output for {key(row)}")
    publish(path, array, replace=True)
    publish(receipt, dict(info, path=str(path.absolute()), sha256=digest(path)))


def load(root, row, signature):
    path, receipt = paths(root, row)
    info = read(receipt)
    if (any(info.get(k) != v for k, v in metadata(row, signature).items())
            or Path(info["path"]).parts[-3:] != path.parts[-3:]):
        raise ValueError(f"Wrong receipt: {receipt}")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != info["sha256"]:
        raise ValueError(f"Checksum mismatch: {path}")
    array = np.load(io.BytesIO(payload), allow_pickle=False)
    if list(array.shape) != info["shape"] or array.dtype != np.float32 or not np.isfinite(array).all():
        raise ValueError(f"Invalid array: {path}")
    return array


def inventory(bench, root, plan_id, count, *, complete):
    contract = read(root / "contract_rank_0.json")
    signature = identity(contract)
    required = dict(plan_sha256=plan_id, gap=1, start_stride=1, representation="posterior_mean",
                    tokens=7, width=1024, dtype="float32", max_pairs=0, max_records_per_rank=0)
    if bench == "robotwin":
        required["cameras"] = list(VIEWS[bench])
    if any(contract.get(k) != v for k, v in required.items()):
        raise ValueError(f"Wrong plan or label contract: {root}")
    world = N_SHARDS[bench]
    for pattern in ("contract_rank_*.json", "_RANK_*_SUCCESS.json"):
        if len(list(root.glob(pattern))) != world:
            raise ValueError(f"Unexpected number of {pattern} in {root}")
    reports = []
    for rank in range(world):
        c = read(root / f"contract_rank_{rank}.json")
        marker = read(root / f"_RANK_{rank}_SUCCESS.json")
        if (identity(c) != signature or marker["rank"] != rank or marker["world_size"] != world
                or marker["contract_sha256"] != signature or marker["smoke"]
                or marker["records"] != marker["expected_rank_records"] or marker["plan_records"] != count):
            raise ValueError(f"Invalid shard {rank} in {root}")
        reports.append(marker)
    if sum(m["records"] for m in reports) != count:
        raise ValueError(f"Wrong label count in {root}")
    if complete:
        success = read(root / "_SUCCESS.json")
        if success["contract_sha256"] != signature or success["records"] != count:
            raise ValueError(f"Wrong success marker: {root}")
    return contract, signature, reports


def statistics(args, episodes, signature):
    # Import only the bundled LA math, without initializing the training framework.
    from latent_action import normalization
    from latent_action.layout import ViewLayout

    views = VIEWS[args.bench]
    used = views[:3]
    layout = ViewLayout(used)
    plan_id = digest(args.plan)

    class Cache:
        def episode(self, row):
            records = episodes[row["index"]]
            arrays = []
            for camera in views:
                a = load(args.labels, records[camera], signature)
                if camera in used:
                    arrays.append(a)
            return np.stack(arrays, axis=1), [True] * len(arrays)

    cache = Cache()
    cache.signature = (identity(dict(contract=signature, plan=plan_id))
                       if args.bench == "vlabench" else signature)
    rows = [dict(index=i, tensor=str(i), split="train") for i in range(len(episodes))]
    stats = normalization.fit(cache, rows, layout, workers=args.workers)
    if args.bench == "robotwin":
        stats.update(mode="per_camera", mean=stats["camera_mean"], std=stats["camera_std"])
    elif args.bench == "libero":
        stats["alignment_sha256"] = digest(args.alignment)
    stats["sha256"] = normalization.checksum(stats)
    normalization.validate(stats, cache.signature, layout)
    return stats


def finalize(args, episodes, *, verify):
    count = len(episodes)*len(VIEWS[args.bench])
    root = args.labels
    contract, signature, reports = inventory(args.bench, root, digest(args.plan), count, complete=verify)
    if not verify and contract.get("producer") != "openlam-public-v1":
        raise ValueError("Refusing to write to an external cache. Use verify for existing labels.")
    if not verify and read(root/"contract.json") != contract:
        raise ValueError("Output contract differs from worker contracts")
    stats = statistics(args, episodes, signature)
    if verify:
        reference = read(args.stats or root / "la_stats.json")
        if reference != stats:
            raise ValueError(f"Recomputed statistics differ: {stats}")
    else:
        publish(root / "la_stats.json", stats)
        publish(root / "_SUCCESS.json", dict(records=count, contract_sha256=signature,
                teacher_step=contract["teacher_step"], ranks=reports, workers=len(reports), smoke=False))
    print(json.dumps(dict(benchmark=args.bench, verified=verify, records=count, stats=stats)), flush=True)
