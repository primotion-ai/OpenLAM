"""Compare fresh model outputs or complete caches to a historical label directory."""
import json

import numpy as np

from . import cache
from .extract import SOURCE, Teacher
from .inputs import VIEWS, WRIST, digest, key, locate, pairs
from .plan import groups


def record_id(row):
    # Only LIBERO restarts local episode numbering in each variant.
    return key(row) if row["suite"] == "libero" else key(row)[1:]


def compare(args, rows, episodes, *, probe):
    reference_plan = args.reference_plan or args.plan
    original = [json.loads(line) for line in reference_plan.read_bytes().splitlines()]
    groups(original, args.bench, args.alignment)
    old = {record_id(r): r for r in original}
    ref_root = args.reference or args.labels
    info, old_sig, _ = cache.inventory(args.bench, ref_root, digest(reference_plan), len(rows), complete=True)
    if info["checkpoint_files_sha256"] != SOURCE:
        raise ValueError("Expected the original step-50000 teacher")
    if probe:
        teacher = Teacher(args)
        indexes = np.linspace(0, len(episodes)-1, min(args.samples, len(episodes)), dtype=int)
        rows = [episodes[i][cam] for i in indexes for cam in VIEWS[args.bench]]
        if args.bench == "libero" and not any(key(r) == WRIST for r in rows):
            rows.append(next(ep[WRIST[2]] for ep in episodes if key(ep[WRIST[2]]) == WRIST))
    else:
        new_info, new_sig, _ = cache.inventory(args.bench, args.labels, digest(args.plan), len(rows), complete=True)
        if new_info["checkpoint_files_sha256"] != SOURCE or args.labels.samefile(ref_root):
            raise ValueError("Select two different caches for the same teacher")

    count = exact = elements = 0
    total = peak = 0.
    minimum_cos = 1.
    for r in rows:
        previous = old[record_id(r)]
        for field in ("length", "start_frame", "image_key", "fps"):
            if previous.get(field) != r.get(field):
                raise ValueError(f"Different camera sequence: {key(r)}")
        target = cache.load(ref_root, previous, old_sig)
        if probe:
            path = locate(r, args.raw, args.repair_video)
            value = np.concatenate([teacher(x) for _, x in pairs(path, r, args.batch_size, args.pairs)])
            target = target[:len(value)]
        else:
            value = cache.load(args.labels, r, new_sig)
        if value.shape != target.shape or not np.isfinite(value).all():
            raise ValueError(f"Invalid comparison array: {key(r)}")
        delta = np.abs(target - value)
        identical = np.array_equal(target, value)
        cosine = 1.0
        if not identical:
            a, b = target.astype(np.float64), value.astype(np.float64)
            denom = max(1e-30, np.linalg.norm(a)*np.linalg.norm(b))
            cosine = float(np.clip((a*b).sum()/denom, -1, 1))
        minimum_cos = min(minimum_cos, cosine)
        exact += identical
        count += len(value)
        elements += value.size
        total += float(delta.sum(dtype=np.float64))
        peak = max(peak, float(delta.max()))
        if probe:
            print(json.dumps(dict(key=key(r), pairs=len(value), cosine=cosine,
                                  max_abs=float(delta.max()), mae=float(delta.mean()))), flush=True)
    print(json.dumps(dict(benchmark=args.bench, records=len(rows), pairs=count, identical_records=exact,
                          min_record_cosine=minimum_cos, max_abs=peak, mae=total/elements)), flush=True)
    if args.max_abs is not None and peak > args.max_abs:
        raise ValueError(f"Maximum absolute difference {peak} exceeds {args.max_abs}")
