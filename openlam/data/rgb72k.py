"""Verify frozen RGB blocks or fetch a named upstream dataset file."""
import argparse
import hashlib
from pathlib import Path

REPOS = {
    "abc": "XDOF/ABC-130k",
    "egostandard": "LightwheelAI/EgoStandard",
    "human1m": "nvidia/PhysicalAI-Human-1M-100K",
    "a1": "InternRobotics/InternData-A1",
    "agibot": "agibot-world/AgiBotWorld-Beta",
    "trex": "zekaiwang/trex_dataset",
    "dexjoco": "darenrenjian/DexJoCo-X",
}


def verify_cache(directory: Path) -> None:
    """Check the ordered, little-endian float32 cache against the evaluation receipt."""
    lines = Path(__file__).with_name("rgb72k.sha256").read_text(encoding="utf-8").splitlines()
    expected_names = [f"{i:05d}.f32" for i in range(0, 72000, 500)]
    names = [row.split("  ")[1] for row in lines]
    if names != expected_names or sorted(p.name for p in directory.glob("*.f32")) != names:
        raise ValueError("Expected all 144 original .f32 blocks and no extra .f32 files")
    for row in lines:
        digest, name = row.split("  ")
        path = directory / name
        if path.stat().st_size != 500 * 2 * 3 * 224 * 224 * 4:
            raise ValueError(f"Unexpected size: {path}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch: {path}")
    print("Verified 144 blocks, 72,000 ordered pairs.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", type=Path, help="Directory with the original .f32 blocks")
    mode.add_argument("--source", choices=sorted(REPOS), help="Fetch one provider file")
    parser.add_argument("--file", help="Exact file path in the provider's dataset repository")
    parser.add_argument("--out", type=Path, default=Path("data/sources"))
    args = parser.parse_args()
    if args.verify:
        if args.file:
            parser.error("--file is only used with --source")
        verify_cache(args.verify)
        return
    if not args.file or Path(args.file).is_absolute() or ".." in Path(args.file).parts:
        parser.error("Specify a relative --file from the dataset repository")
    from huggingface_hub import HfApi, hf_hub_download

    repo = REPOS[args.source]
    revision = HfApi().dataset_info(repo).sha
    path = hf_hub_download(repo_id=repo, repo_type="dataset", filename=args.file,
                           revision=revision, local_dir=args.out / args.source)
    with Path(path).open("rb") as stream:
        print(repo, revision, hashlib.file_digest(stream, "sha256").hexdigest(), path)


if __name__ == "__main__":
    main()
