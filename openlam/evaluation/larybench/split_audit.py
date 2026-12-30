"""Audit pinned LARYBench splits without changing the official task or its scores.

Writes one record for each flagged validation row and separate, unscored
validation row IDs for sensitivity checks. Row IDs are one-based data records,
excluding the header. A matching metadata key is not a decoded-pixel comparison.
"""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

from .protocol import PLAN

SEEDS = {
    "seed_ssv2.csv": "2c5c209c044ed82dd2d206cae4c6f449ed339b8f1cddd49756fbb334a2888972",
    "seed_egodex.csv": "c439185cc42e991ec30b243930ffcfc3a88a208f7e0c81a18be7096d0f721349",
}


def records(path: Path) -> Iterator[tuple[int, dict[str, str]]]:
    """Yield one-based CSV record numbers, independent of multiline fields."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        yield from enumerate(csv.DictReader(stream), 1)


def check_inputs(data: Path) -> dict[str, str]:
    """Verify upstream metadata before resolving identities."""
    hashes = dict(SEEDS)
    for entry in Path(__file__).with_name("metadata.sha256").read_text().splitlines():
        digest, name = entry.split()
        if name.startswith(("human_1st_", "vlabench_")):
            hashes[name] = digest
    if len(hashes) != 6:
        raise ValueError("Expected all six input digests")
    for name, digest in hashes.items():
        if hashlib.sha256((data / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected metadata bytes in {name}")
    return hashes


def clip_key(row: dict[str, str], seeds: list[tuple[str, str]]) -> tuple:
    """Follow the pinned prepare_ssv2_egodex.py source, time and reversal rules."""
    match = re.fullmatch(r"(\d+)_(\d+)(_rev)?\.mp4", row["video_path"].split("/")[-1])
    if not match:
        raise ValueError(row["video_path"])
    seed, part, reverse = match.groups()
    video, annotations = seeds[int(seed)]
    source = video.rsplit("/", 1)[-1]
    if row["dataset"] == "EgoDex":
        if "/unzipped/" in video:
            source = video.split("/unzipped/", 1)[1]
        if row["video_path"].split("/")[-2] != Path(video).stem:
            raise ValueError("Clip parent disagrees with seed")
    line = annotations.replace("\\n", "\n").strip().split("\n")[int(part)]
    times = re.search(r"(\d+\.?\d*)\s*-\s*(\d+\.?\d*)", line)
    if not times:
        raise ValueError("Missing source interval")
    start, end = map(float, times.groups())
    indices = tuple(map(int, row["sample_indices"].split(",")))
    if end <= start or len(indices) != 9:
        raise ValueError("Invalid clip interval or sampled frames")
    return source, start, round(end - start, 2), bool(reverse), indices


def humans(data: Path, out: Path) -> dict:
    """Match only audited sources and retain a training witness for every hit."""
    result = {}
    with (out / "human_matches.csv").open("x", newline="", encoding="utf8") as dest, \
            (out / "human_no_shared_interval.csv").open("x", newline="", encoding="utf8") as keep:
        writer = csv.writer(dest)
        writer.writerow(["dataset", "val_record", "train_record", "val_clip", "train_clip",
                         "source", "start_s", "duration_s", "reverse", "sample_indices",
                         "val_action", "train_action", "same_label"])
        subset = csv.writer(keep)
        subset.writerow(["dataset", "val_record"])
        for ds in ("EgoDex", "SSv2"):
            seeds = [(r["video_path"], r["seed_output"])
                     for _, r in records(data / f"seed_{ds.lower()}.csv")]
            training, segments, sources, paths = {}, set(), set(), set()
            for i, row in records(data / "human_1st_metadata_train.csv"):
                if row["dataset"] != ds:
                    continue
                key = clip_key(row, seeds)
                sources.add(key[0])
                segments.add(key[:3])
                paths.add(row["video_path"])
                training.setdefault(key, {}).setdefault(row["action"], (i, row["video_path"]))
            counts = Counter()
            unique = set()
            for i, row in records(data / "human_1st_metadata_val.csv"):
                if row["dataset"] != ds:
                    continue
                key = clip_key(row, seeds)
                counts["validation"] += 1
                counts["same_clip_path"] += row["video_path"] in paths
                counts["same_source"] += key[0] in sources
                counts["same_interval"] += key[:3] in segments
                if key[:3] not in segments:
                    subset.writerow([ds, i])
                    counts["no_shared_interval"] += 1
                if key not in training:
                    continue
                unique.add(key)
                labels = training[key]
                same = row["action"] in labels
                action = row["action"] if same else next(iter(labels))
                train_id, train_path = labels[action]
                counts["same_spec"] += 1
                counts["same_label"] += same
                writer.writerow([ds, i, train_id, row["video_path"], train_path, *key[:4],
                                 row["sample_indices"], row["action"], action, int(same)])
            counts["distinct_matched_keys"] = len(unique)
            result[ds] = dict(counts)
            del seeds, training, segments, sources, paths
    return result


def vlabench(data: Path, out: Path) -> dict:
    """Report directed pairs and the two endpoint intersections separately."""
    pairs, frames, groups = set(), {}, set()
    for i, row in records(data / "vlabench_metadata_train.csv"):
        src, tgt = row["src_img"], row["tgt_img"]
        pairs.add((src, tgt))
        groups.add(src.rsplit("/", 1)[0])
        for path in (src, tgt):
            frames.setdefault(path, (i, src, tgt))
    counts = Counter()
    with (out / "vlabench_matches.csv").open("x", newline="", encoding="utf8") as dest, \
            (out / "vlabench_no_shared_frame.csv").open("x", newline="", encoding="utf8") as keep:
        writer = csv.writer(dest)
        writer.writerow(["val_record", "val_src", "val_tgt", "train_record_for_src",
                         "train_src_1", "train_tgt_1", "train_record_for_tgt",
                         "train_src_2", "train_tgt_2", "same_ordered_pair"])
        subset = csv.writer(keep)
        subset.writerow(["val_record"])
        for i, row in records(data / "vlabench_metadata_val.csv"):
            src, tgt = row["src_img"], row["tgt_img"]
            n = int(src in frames) + int(tgt in frames)
            counts["validation"] += 1
            counts["ordered_pair"] += (src, tgt) in pairs
            counts["reversed_pair"] += (tgt, src) in pairs
            counts["same_episode"] += src.rsplit("/", 1)[0] in groups
            counts["src_in_train"] += src in frames
            counts["tgt_in_train"] += tgt in frames
            counts["any_frame"] += n > 0
            counts["both_frames"] += n == 2
            if n:
                writer.writerow([i, src, tgt, *frames.get(src, ("", "", "")),
                                 *frames.get(tgt, ("", "", "")), int((src, tgt) in pairs)])
            else:
                counts["no_shared_frame"] += 1
                subset.writerow([i])
    return dict(counts)


def main() -> None:
    """Create a new audit directory. Never edit official metadata or infer scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    hashes = check_inputs(args.metadata)
    args.out.mkdir(parents=True, exist_ok=False)
    report = {"upstream": PLAN["upstream_commit"], "input_sha256": hashes,
              "scope": "validation metadata only, not scored rows or decoded pixels",
              "human_sources": humans(args.metadata, args.out),
              "vlabench": vlabench(args.metadata, args.out)}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
