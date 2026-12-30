"""Download and verify one LARYBench task against the OpenLAM evaluation protocol."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol.json").read_bytes())
TASKS = {item["dataset"]: item for item in PROTOCOL["tasks"]}
FOLDERS = {
    "calvin": "calvin/",
    "vlabench": "vlabench/",
    "robocoin": "robocoin_10/",
    "agibotbeta": "agibot_45/",
}
REPOSITORY = "meituan-longcat/LARYBench"
REVISION = "c3ac0ea604bb1e648c00d13a6d781a1d7d57b692"


def checksums(path: Path) -> dict[str, str]:
    """Read a sha256sum file keyed by relative path."""
    return {name: digest for digest, name in (
        line.split("  ", 1) for line in path.read_text(encoding="utf-8").splitlines()
    )}


def verify(path: Path, expected: str) -> None:
    """Check an existing file without loading the archive into memory."""
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def task_folders(task: str, metadata: Path) -> tuple[str, ...]:
    """Validate both CSVs and select only media referenced by this benchmark."""
    hashes = checksums(HERE / "metadata.sha256")
    sources = set()
    for split in TASKS[task]["splits"]:
        name = f"{task}_metadata_{split}.csv"
        verify(metadata / name, hashes[name])
        if task not in FOLDERS:
            with (metadata / name).open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    sources.add(row["video_path"].split("/")[0])
    if task in FOLDERS:
        return ("regression/" + FOLDERS[task],)
    unknown = sources.difference(PROTOCOL["nested"], PROTOCOL["direct"])
    if unknown:
        raise ValueError(f"Unexpected sources: {sorted(unknown)}")
    for source in sorted(sources.intersection(PROTOCOL["direct"])):
        print(f"{source} requires a separate download. See the LARYBench README.")
    return tuple(f"classification/{s}/" for s in sorted(sources.intersection(PROTOCOL["nested"])))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sorted(TASKS), required=True)
    parser.add_argument("--metadata", type=Path, default=Path("upstream/LARYBench/data"))
    parser.add_argument("--out", type=Path, default=Path("data/archives"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--download", action="store_true", help="Download missing archives and verify them")
    mode.add_argument("--verify", action="store_true", help="Check all selected archives offline")
    args = parser.parse_args()
    prefixes = task_folders(args.task, args.metadata)
    archives = checksums(HERE / "archives.sha256")
    selected = [p for p in archives if p.startswith(prefixes)]
    if not selected:
        parser.error("No archives match this task")
    print(f"{args.task}: metadata verified, {len(selected)} archives")
    if not (args.download or args.verify):
        print("Preview only. Use --download to fetch the archives or --verify to check local files.")
        return
    for name in selected:
        path = args.out / name
        if args.download and not path.exists():
            from huggingface_hub import hf_hub_download

            hf_hub_download(repo_id=REPOSITORY, repo_type="dataset", filename=name,
                            revision=REVISION, local_dir=args.out)
        verify(path, archives[name])
    print(f"Verified {len(selected)} archives under {args.out}.")


if __name__ == "__main__":
    main()
