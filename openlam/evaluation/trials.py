"""Summarize completed policy trials from a single benchmark and checkpoint."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Iterable


def summarize(lines: Iterable[str], benchmark: str) -> dict:
    """Count each episode once. VLABench weights tasks equally within each track."""
    group = {"DexJoCo-X": "hand", "VLABench": "track"}.get(benchmark)
    counts = defaultdict(list)
    seen = set()
    fields = {"benchmark", "task", "episode", "success"}
    if group:
        fields.add(group)
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or row.keys() != fields:
            raise ValueError(f"Line {number} expects {sorted(fields)}")
        if row["benchmark"] != benchmark or type(row["success"]) is not bool:
            raise ValueError(
                f"Line {number} needs benchmark {benchmark} and a boolean outcome"
            )
        for key in fields - {"success", "episode"}:
            if (
                not isinstance(row[key], str)
                or not row[key].strip()
                or row[key] != row[key].strip()
            ):
                raise ValueError(f"Invalid {key} at line {number}")
        episode = row["episode"]
        if type(episode) is not int or episode < 0:
            raise ValueError(f"Invalid episode number at line {number}")
        task = row["task"]
        if benchmark == "YAM" and task == "plug_insertion":
            task = "socket"  # Alias from earlier trial-log examples.
        key = (row.get(group), task)
        if (*key, episode) in seen:
            raise ValueError(f"Duplicate episode at line {number}")
        seen.add((*key, episode))
        counts[key].append(row["success"])
    if not counts:
        raise ValueError("No completed trials")
    tasks = []
    tracks = defaultdict(list)
    for (group_name, task), outcomes in sorted(counts.items()):
        entry = dict(
            task=task,
            successes=sum(outcomes),
            attempts=len(outcomes),
            success_rate=mean(outcomes),
        )
        if group:
            entry[group] = group_name
        if group == "track":
            tracks[group_name].append(entry["success_rate"])
        tasks.append(entry)
    result = dict(benchmark=benchmark, tasks=tasks)
    if tracks:
        if len(tracks) != 5:
            raise ValueError("VLABench needs five tracks for the reported average")
        result["track_rates"] = {name: mean(values) for name, values in tracks.items()}
        result["mean_track_success"] = mean(result["track_rates"].values())
    return result


def run(benchmarks: tuple[str, ...]) -> None:
    """Read a JSONL file produced from a benchmark's episode outcomes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        choices=benchmarks,
        required=len(benchmarks) > 1,
        default=benchmarks[0],
    )
    parser.add_argument(
        "--trials", type=Path, required=True, help="One completed episode per JSON line"
    )
    args = parser.parse_args()
    try:
        with args.trials.open(encoding="utf-8") as source:
            result = summarize(source, args.benchmark)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    run(("YAM", "Piper", "Wuji"))
