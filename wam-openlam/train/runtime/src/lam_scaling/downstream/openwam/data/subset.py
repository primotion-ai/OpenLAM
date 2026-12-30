"""Materialize immutable cached RoboCasa cohorts without decoding or teacher inference."""

from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lam_scaling.settings import load_settings


def digest_file(path: Path) -> str:
    """Hash a small contract or normalization artifact."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_records(manifest: dict, selection: dict, per_task: int) -> tuple[list, list]:
    """Take a nested task prefix, preserving the parent's separate validation episodes."""
    if not 0 < per_task <= 27 or selection["seed"] != 0:
        raise ValueError("Expected seed-zero prefix within the audited 27 training episodes")
    records = manifest["records"]
    train = []
    for task, spec in sorted(selection["tasks"].items()):
        ids = set(spec["source_episode_indices"][:per_task])
        chosen = [r for r in records if r["task"] == task and r["source_episode_index"] in ids]
        if len(chosen) != per_task or any(r["split"] != "train" for r in chosen):
            raise ValueError(f"Missing, duplicate or held-out episode in task {task}")
        train.extend(sorted(chosen, key=lambda r: (r["repo"], r["episode"])))
    val = [r for r in records if r["split"] == "val"]

    def keys(rows):
        return {(r["repo"], r["episode"]) for r in rows}

    if len(keys(train)) != len(train) or len(keys(val)) != len(val) or keys(train) & keys(val):
        raise ValueError("Duplicate physical episode or train/validation overlap")
    return train, val


def link_immutable(source: Path, target: Path) -> dict:
    """Create a real hardlink and prove byte identity through device/inode/size."""
    target.parent.mkdir(parents=True, exist_ok=True)
    os.link(source, target)
    a, b = source.stat(), target.stat()
    if (a.st_dev, a.st_ino, a.st_size) != (b.st_dev, b.st_ino, b.st_size):
        raise ValueError("Hardlink identity mismatch")
    return {"source": str(source), "target": str(target), "bytes": a.st_size, "inode": a.st_ino}


def prepare_cached_subset(config_path: Path, output: Path) -> dict:
    """Publish separate train/validation cache roots after all asset and cohort checks."""
    cfg = load_settings(config_path)
    allowed = {"schema_version", "kind", "source_cache", "per_task", "seed", "dependency"}
    if (
        set(cfg) - {"metadata_sources"} != allowed
        or cfg["schema_version"] != 1
        or cfg["kind"] != "openwam_robocasa_cached_subset"
        or cfg["seed"] != 0
        or cfg["per_task"] not in {10, 20}
    ):
        raise ValueError("Unsupported cached subset preparation recipe")
    per_task = cfg["per_task"]
    train_count = 300 * per_task
    source = Path(cfg["source_cache"]).resolve()
    output = output.resolve()
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("New cohort must live outside the existing cache directory")
    published_output = output
    output = Path(str(published_output) + ".partial")
    if output.exists() or published_output.exists():
        raise FileExistsError(published_output)
    sys.path.insert(0, str(Path(cfg["dependency"]).resolve()))
    import numpy as np
    import pandas as pd
    import torch
    from openwam.dataloader.utils.stats_computation.robocasa365_stats_computation import (
        StatsAccumulator,
        _stats_payload,
    )

    parent = json.loads((source / "manifest.json").read_text())
    signature = hashlib.sha256(json.dumps(parent, sort_keys=True).encode()).hexdigest()
    if (source / "READY").read_text().strip() != signature:
        raise ValueError("Unpublished source cache")
    selection_path = Path(parent["selection"])
    if digest_file(selection_path) != parent["selection_sha256"]:
        raise ValueError("Parent selection bytes changed")
    selection = json.loads(selection_path.read_text())
    train, val = select_records(parent, selection, cfg["per_task"])
    counts = collections.Counter(r["task"] for r in train)
    if len(counts) != 300 or set(counts.values()) != {per_task} or len(val) != 900:
        raise ValueError(f"Expected 300x{per_task} training episodes and the existing 900 holdouts")
    output.mkdir(parents=True)
    selection_receipt = {
        "seed": 0,
        "per_task": per_task,
        "rule": f"first{per_task} of the pinned seed0 task permutation",
        "parent_selection": str(selection_path),
        "parent_selection_sha256": digest_file(selection_path),
        "parent_cache": str(source),
        "metadata_sources": cfg.get("metadata_sources", [parent["data"]]),
        "parent_cache_manifest_sha256": digest_file(source / "manifest.json"),
        "records": train,
    }
    selected_path = output / f"selection_{train_count}.json"
    selected_path.write_text(json.dumps(selection_receipt, indent=2))
    metadata_sources = cfg.get("metadata_sources", [parent["data"]])
    if not isinstance(metadata_sources, list) or not metadata_sources:
        raise ValueError("metadata_sources must be a nonempty list of metadata roots")
    frames = {}
    metadata_templates = {}
    for repo in sorted({r["repo"] for r in train + val}):
        metas = [Path(path) / repo / "meta" for path in metadata_sources]
        paths = [p for meta in metas for p in sorted((meta / "episodes").rglob("*.parquet"))]
        if not paths:
            raise ValueError(f"No episode metadata found for {repo}")
        frames[repo] = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
        if frames[repo].episode_index.duplicated().any():
            raise ValueError(f"Duplicate episode metadata in {repo}")
        metadata_templates[repo] = metas[0]
    roots = {"train": output / f"train_{train_count}", "val": output / "validation_900"}
    receipts = []
    manifests = {}
    for split, records in (("train", train), ("val", val)):
        root = roots[split]
        root.mkdir()
        # These are cache-reader metadata views, not repacked raw RGB/LeRobot exports.
        # The native reader's row/video reads are replaced by immutable per-episode caches.
        for repo in sorted({r["repo"] for r in records}):
            old_meta = metadata_templates[repo]
            meta = root / "source_metadata" / repo / "meta"
            meta.mkdir(parents=True)
            ids = {r["episode"] for r in records if r["repo"] == repo}
            frame = frames[repo]
            frame = frame[frame.episode_index.isin(ids)].copy()
            if len(frame) != len(ids):
                raise ValueError("Missing metadata episode")
            for p in old_meta.iterdir():
                if p.is_file():
                    shutil.copy2(p, meta / p.name)
            info = json.loads((meta / "info.json").read_text())
            info["total_episodes"] = len(frame)
            info["total_frames"] = int(frame["length"].sum())
            info["splits"] = {"train": f"0:{len(frame)}"}
            info["cache_metadata_only"] = True
            (meta / "info.json").write_text(json.dumps(info, indent=2))
            dest = meta / "episodes/chunk-000/file-000.parquet"
            dest.parent.mkdir(parents=True)
            frame.to_parquet(dest, index=False)

        def materialize(r):
            key = Path(r["repo"]) / f"episode_{r['episode']:06d}"
            evidence = []
            rows_src = (source / "rows" / key).with_suffix(".npz")
            with np.load(rows_src, allow_pickle=False) as rows:
                if (
                    rows["action"].shape != (r["length"], 15)
                    or rows["state"].shape != (r["length"], 19)
                    or not np.isfinite(rows["action"]).all()
                    or not np.isfinite(rows["state"]).all()
                ):
                    raise ValueError(f"Invalid native rows: {key}")
            evidence.append(link_immutable(rows_src, (root / "rows" / key).with_suffix(".npz")))
            for kind, expected_shape, dtype in (
                ("video", (r["length"] - 1, 48, 3, 24, 20), np.uint16),
                ("la", (r["length"] - 4, 3, 7, 128), np.float32),
            ):
                src = (Path(parent[f"{kind}_cache"]) / key).with_suffix(".npy")
                sidecar = json.loads(src.with_suffix(".json").read_text())
                arr = np.load(src, mmap_mode="r", allow_pickle=False)
                valid = arr.shape == expected_shape and arr.dtype == dtype
                arr._mmap.close()
                if not valid:
                    raise ValueError(f"Invalid {kind} cache shape/dtype: {key}")
                if kind == "video":
                    valid = (
                        sidecar["validated"]
                        and sidecar["config_hash"] == parent["video_signature"]
                        and sidecar["episode"] == r["episode"]
                        and sidecar["length"] == r["length"]
                        and sidecar["bytes"] == src.stat().st_size
                    )
                else:
                    rec = sidecar["record"]
                    valid = (
                        sidecar["signature"] == parent["la_signature"]
                        and rec["repo"] == r["repo"]
                        and rec["episode"] == r["episode"]
                        and rec["length"] == r["length"]
                        and len(rec["cameras"]) == 3
                    )
                if not valid:
                    raise ValueError(f"Encoder identity mismatch: {kind}/{key}")
                dst = (root / f"{kind}_latent" / key).with_suffix(".npy")
                evidence.append(link_immutable(src, dst))
                evidence.append(link_immutable(src.with_suffix(".json"), dst.with_suffix(".json")))
            return evidence

        with ThreadPoolExecutor(max_workers=12) as pool:
            for i, evidence in enumerate(pool.map(materialize, records), 1):
                receipts.extend(evidence)
                if i % 500 == 0:
                    print(
                        json.dumps({"stage": "materialized", "split": split, "episodes": i}),
                        flush=True,
                    )
        for prompt in sorted({r["prompt"] for r in records}):
            key = hashlib.sha256(prompt.encode()).hexdigest() + ".pt"
            src = Path(parent["text_cache"]) / key
            text = torch.load(src, map_location="cpu", weights_only=False)
            if text["prompt"] != prompt or text["signature"] != parent["text_signature"]:
                raise ValueError("Text identity mismatch")
            receipts.append(link_immutable(src, root / "text" / key))
        m = dict(parent)
        m.update(
            version=f"human300-{per_task}per-task-seed0-train{train_count}-val900",
            selection=str(selected_path),
            selection_sha256=digest_file(selected_path),
            data=str(root / "source_metadata"),
            video_cache=str(root / "video_latent"),
            la_cache=str(root / "la_latent"),
            text_cache=str(root / "text"),
            normalization_scope=f"{train_count} training episodes only; unchanged native statistics algorithm",
            split_rule=f"train:first{per_task}; validation:unchanged indices27:30 of parent seed0 order",
            counts={
                f"{split}_episodes": len(records),
                f"{split}_windows": sum(r["length"] - 1 for r in records),
            },
            materialization="immutable hardlinks; same underlying bytes as the original encoder caches",
            source_cache=str(source),
            source_cache_manifest_sha256=digest_file(source / "manifest.json"),
            metadata_scope="selected episode metadata; raw packed RGB shards are not duplicated",
            records=records,
        )
        manifests[split] = m

    # Same estimator and shard grouping as the original cache, fitted on training only.
    aa, ss = StatsAccumulator(15, seed=42), StatsAccumulator(19, seed=43)
    for repo, frame in frames.items():
        ids = {r["episode"] for r in train if r["repo"] == repo}
        selected = frame[frame.episode_index.isin(ids)]
        for _, group in selected.groupby(["data/chunk_index", "data/file_index"]):
            actions, states = [], []
            for ep in group.episode_index:
                with np.load(roots["train"] / "rows" / repo / f"episode_{int(ep):06d}.npz") as data:
                    actions.append(data["action"].copy())
                    states.append(data["state"].copy())
            aa.update(np.concatenate(actions))
            ss.update(np.concatenate(states))
    if aa.count != sum(r["length"] for r in train) or ss.count != aa.count:
        raise ValueError("Normalization count differs from selected training frames")
    stats = _stats_payload(aa, ss)
    np.save(roots["train"] / "normalization_stats.npy", stats)
    shutil.copy2(
        roots["train"] / "normalization_stats.npy", roots["val"] / "normalization_stats.npy"
    )
    for split, root in roots.items():
        m = manifests[split]
        m["normalization_stats_sha256"] = digest_file(root / "normalization_stats.npy")
        (root / "manifest.json").write_text(json.dumps(m, indent=2))
    (output / "materialization.json").write_text(json.dumps(receipts))
    n = sum(r["length"] - 1 for r in train)
    report = {
        "status": "materialized_pending_reader_validation",
        "preparation_code_sha256": digest_file(Path(__file__)),
        "preparation_config_sha256": digest_file(config_path),
        "tasks": 300,
        "training_episodes": len(train),
        "validation_episodes": len(val),
        "training_windows": n,
        "validation_windows": sum(r["length"] - 1 for r in val),
        "global_batch": 512,
        "epoch_steps_ceil": math.ceil(n / 512),
        "full_batches": n // 512,
        "final_unique_windows": n % 512,
        "next_epoch_fill_windows": (-n) % 512,
        "normalization_frames": aa.count,
        "hardlinks": len(receipts),
        "logical_bytes": sum(x["bytes"] for x in receipts),
        "roots": {k: str(v) for k, v in roots.items()},
    }
    # Publication happens only after actual reader, tail and disjointness checks.
    from .legacy_robocasa import Human30

    for split, root in roots.items():
        m = manifests[split]
        (root / "READY").write_text(
            hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()
        )
    try:
        checks = 0
        for split, root in roots.items():
            ds = Human30(str(root), split)
            if len(ds) != report["training_windows" if split == "train" else "validation_windows"]:
                raise ValueError("Published reader window count differs")
            seen = set()
            for index, r in enumerate(ds.rows):
                if r["task"] in seen:
                    continue
                seen.add(r["task"])
                for start in (0, r["length"] - 2):
                    item = ds[int(ds.cum[index]) + start]
                    expected = torch.tensor(
                        [start + 4 * j + 4 < r["length"] for j in range(8)]
                    ).reshape(8, 1)
                    if not torch.equal(item["la_valid"], expected):
                        raise ValueError("Tail LA mask changed")
                    if not all(
                        torch.isfinite(x).all() for x in item.values() if x.is_floating_point()
                    ):
                        raise ValueError("Nonfinite real reader output")
                    if start == r["length"] - 2 and item["la_targets"].count_nonzero():
                        raise ValueError("Invalid tail LA targets are not zero")
                    checks += 1
        report.update(status="passed", real_reader_checks=checks)
        for split, root in roots.items():
            m = manifests[split]
            for key in ("selection", "data", "video_cache", "la_cache", "text_cache"):
                m[key] = str(published_output / Path(m[key]).relative_to(output))
            (root / "manifest.json").write_text(json.dumps(m, indent=2))
            (root / "READY").write_text(
                hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()
            )
        for item in receipts:
            item["target"] = str(published_output / Path(item["target"]).relative_to(output))
        (output / "materialization.json").write_text(json.dumps(receipts))
        report["roots"] = {
            k: str(published_output / v.relative_to(output)) for k, v in roots.items()
        }
        (output / "report.json").write_text(json.dumps(report, indent=2))
        (output / "READY").write_text(digest_file(output / "report.json"))
        output.rename(published_output)
    except BaseException:
        for root in roots.values():
            (root / "READY").unlink(missing_ok=True)
        raise
    print(json.dumps(report), flush=True)
    return report
