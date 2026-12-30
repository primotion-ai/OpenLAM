"""Freeze task-aware episode subsets using OpenWAM's existing parent permutation.

The ratio selects demonstrations within each task; it is not a probability of
drawing that task during SGD. Increasing a ratio gives nested episode sets.
"""

import math
from pathlib import Path

from lam_scaling.artifacts import directory_lock, file_sha256, read_json, write_json
from lam_scaling.data.identity import digest
from lam_scaling.settings import load_settings, resolve_file


def choose_subset(config: dict, parent: dict, splits: dict, rows: list[dict]) -> dict:
    """Pure selection logic; rows carry repo, episode_index and original source IDs."""
    allowed = {
        "schema_version",
        "benchmark",
        "dataset_dir",
        "parent_selection",
        "parent_selection_sha256",
        "official_splits",
        "official_splits_sha256",
        "sampling_unit",
        "sampling_ratio",
        "seed",
        "task_group",
        "include_tasks",
        "exclude_tasks",
        "sources",
        "task_overrides",
    }
    if (
        set(config) - allowed
        or config.get("schema_version") != 1
        or config.get("benchmark") != "robocasa"
    ):
        raise ValueError("Unsupported sampling settings")
    if config["sampling_unit"] != "episode" or config["seed"] != parent["seed"]:
        raise ValueError("Use the frozen parent's episode permutation and seed")
    groups = {**splits["PRETRAINING_TASKS"], **splits["TARGET_TASKS"]}
    tasks = set(groups[config["task_group"]])
    included, excluded = set(config.get("include_tasks", [])), set(config.get("exclude_tasks", []))
    if (included | excluded) - tasks:
        raise ValueError("Task filter names are outside the selected group")
    tasks = (tasks & included if included else tasks) - excluded
    if not tasks or tasks - set(parent["tasks"]):
        raise ValueError("Selected task group has no eligible training demonstrations")
    if tasks & set(splits["TARGET_TASKS"]["composite_unseen"]):
        raise ValueError("Unseen benchmark tasks cannot enter the training subset")
    sources, overrides = config.get("sources", {}), config.get("task_overrides", {})
    if set(sources) - set(parent["repositories"]) or set(overrides) - tasks:
        raise ValueError("Unknown source/task override")
    for block in list(sources.values()) + list(overrides.values()):
        if set(block) - {"sampling_ratio", "demos_per_task"} or len(block) != 1:
            raise ValueError("Each override declares exactly one ratio or demonstration count")
    by_key, used = {}, set()
    for row in rows:
        key = (row["source_prefix"], int(row["source_episode_index"]))
        eid = (row["repo"], int(row["episode_index"]))
        if key in by_key or eid in used:
            raise ValueError("Duplicate physical episode or converted episode index")
        by_key[key] = row
        used.add(eid)
    selected, details, counts = {}, {}, {}
    for task in sorted(tasks):
        spec = parent["tasks"][task]
        order = spec["source_episode_indices"]
        if not order or len(set(order)) != len(order):
            raise ValueError("Parent permutation must be nonempty and unique")
        available = [by_key[(spec["source_prefix"], int(i))] for i in order]
        repos = {r["repo"] for r in available}
        if len(repos) != 1:
            raise ValueError("A task must have one unambiguous source repository")
        repo = next(iter(repos))
        if not {int(r["episode_index"]) for r in available} <= set(parent["repositories"][repo]):
            raise ValueError("Physical episode mapping disagrees with parent manifest")
        rule = overrides.get(task, sources.get(repo, {"sampling_ratio": config["sampling_ratio"]}))
        if "demos_per_task" in rule:
            count = rule["demos_per_task"]
            if type(count) is not int or not 0 <= count <= len(order):
                raise ValueError("Demonstration count exceeds the frozen population")
        else:
            ratio = rule["sampling_ratio"]
            if type(ratio) not in (int, float) or not math.isfinite(ratio) or not 0 <= ratio <= 1:
                raise ValueError("Sampling ratio must be finite and between 0 and 1")
            count = math.floor(len(order) * ratio + 1e-12)
        if count == 0:
            continue
        chosen = available[:count]
        selected.setdefault(repo, []).extend(int(r["episode_index"]) for r in chosen)
        details[task] = {
            "source_prefix": spec["source_prefix"],
            "source_episode_indices": order[:count],
        }
        counts[task] = {
            "available": len(order),
            "selected": count,
            "frames": sum(int(r["length"]) for r in chosen),
            "rule": rule,
        }
    if not selected:
        raise ValueError("Sampling selected zero episodes")
    return {
        "seed": parent["seed"],
        "sampling_unit": "episode",
        "sampling_ratio": config["sampling_ratio"],
        "task_group": config["task_group"],
        "method": "prefix of frozen official per-task permutation; floor(ratio * demos)",
        "parent_selection": config["parent_selection"],
        "parent_selection_sha256": config["parent_selection_sha256"],
        "repositories": {k: sorted(v) for k, v in sorted(selected.items())},
        "tasks": details,
        "task_counts": counts,
    }


def freeze_selection(config_path: Path, output: Path) -> dict:
    """Read only episode metadata, freeze a selection and publish its complete identity."""
    import pyarrow.parquet as pq

    config = load_settings(config_path)
    for key in ("parent_selection", "official_splits"):
        resolve_file(config, key, config_path.parent)
    parent, splits = (
        read_json(Path(config["parent_selection"])),
        read_json(Path(config["official_splits"])),
    )
    rows, metadata = [], {}
    for repo in sorted(parent["repositories"]):
        root = (Path(config["dataset_dir"]) / repo).resolve()
        if not root.is_relative_to(Path(config["dataset_dir"]).resolve()):
            raise ValueError("Source path escapes the dataset")
        for path in sorted((root / "meta/episodes").rglob("*.parquet")):
            metadata[str(path)] = file_sha256(path)
            rows.extend(
                {**r, "repo": repo}
                for r in pq.read_table(
                    path,
                    columns=["episode_index", "source_episode_index", "source_prefix", "length"],
                ).to_pylist()
            )
    selection = choose_subset(config, parent, splits, rows)
    identity = {"config": config, "metadata_sha256": metadata}
    with directory_lock(output):
        if (output / "_SUCCESS").exists():
            receipt = read_json(output / "_SUCCESS")
            if receipt["identity_sha256"] != digest(identity) or receipt[
                "selection_sha256"
            ] != file_sha256(output / "selection.json"):
                raise ValueError("Existing selection differs; choose a new version directory")
            return receipt
        write_json(output / "identity.json", identity)
        write_json(output / "selection.json", selection)
        receipt = {
            "schema_version": 1,
            "identity_sha256": digest(identity),
            "selection_sha256": file_sha256(output / "selection.json"),
            "task_group": config["task_group"],
            "tasks": len(selection["tasks"]),
            "episodes": sum(map(len, selection["repositories"].values())),
            "frames": sum(r["frames"] for r in selection["task_counts"].values()),
            "training_sampling": "uniform native frame starts over selected episodes",
            "production_training_executed": False,
        }
        write_json(output / "_SUCCESS", receipt)
        return receipt
