"""Prepare or verify OpenWAM LA labels without launching SFT."""
import argparse
import json
import os
from pathlib import Path

from . import cache, plan
from .compare import compare
from .extract import extract
from .inputs import REPAIR, VIEWS

TRAIN = Path(__file__).resolve().parents[1]


def path(name, default):
    return Path(os.getenv(name, default)).absolute()


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bench", choices=VIEWS)
    parser.add_argument("--stage", choices=("plan", "extract", "stats", "all", "verify", "probe", "compare"),
                        default="all")
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--weights", type=Path, default=path("OPENLAM_ENCODER", TRAIN.parents[1]/"weights/OpenLAM-14B-encoder"))
    parser.add_argument("--device", default=f"cuda:{os.getenv('LOCAL_RANK', 0)}")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--path-map", type=Path, nargs=2, metavar=("LOCAL", "RECORDED"),
                        help="Change the path prefix stored in a rebuilt legacy plan")
    parser.add_argument("--repair-video", type=Path, default=os.getenv("LIBERO_REPAIR_VIDEO"))
    parser.add_argument("--repair-parquet", type=Path)
    parser.add_argument("--stats", type=Path, help="Reference statistics for verify")
    parser.add_argument("--reference", type=Path, help="Historical labels for probe or compare")
    parser.add_argument("--reference-plan", type=Path)
    parser.add_argument("--samples", type=int, default=1, help="Episodes for probe")
    parser.add_argument("--pairs", type=int, default=1, help="First N pairs per episode/view for probe")
    parser.add_argument("--max-abs", type=float, help="Fail comparison above this error (0 for exact)")
    args = parser.parse_args()
    if min(args.workers, args.batch_size, args.pairs, args.samples) < 1:
        parser.error("Counts must be positive")
    if int(os.getenv("WORLD_SIZE", 1)) > 1 and args.stage != "extract":
        parser.error("Use torchrun only with --stage extract")
    if args.stage == "compare" and not args.reference:
        parser.error("compare requires --reference")
    if args.max_abs is not None and not 0 <= args.max_abs < float("inf"):
        parser.error("--max-abs must be finite and nonnegative")
    root = path("OPENLAM_DATA_ROOT", TRAIN/"data") / args.bench
    if args.bench == "vlabench":
        root = path("VLABENCH_WORK", root)
    raw, name, labels = {
        "libero": (path("LIBERO_RAW_ROOT", root/"raw"), root/"libero_gap1.jsonl", "LIBERO_TEACHER_CACHE"),
        "robotwin": (path("ROBOTWIN_RAW_ROOT", root/"demo_clean"),
                     path("ROBOTWIN_PLAN", root/"robotwin_official_gap1.jsonl"), "ROBOTWIN_LA_CACHE"),
        "vlabench": (path("VLABENCH_RAW", root/"raw"), root/"vlabench_gap1.jsonl", "VLABENCH_LABELS"),
    }[args.bench]
    args.raw = (args.raw or raw).absolute()
    args.labels = (args.labels or path(labels, root/"labels")).absolute()
    args.plan = (args.plan or name).absolute()
    args.alignment = path("LIBERO_LA_ALIGNMENT", TRAIN/"libero/code/config/alignment.json")
    args.repair_video = (args.repair_video or root/REPAIR).absolute()
    args.dataset = path("VLABENCH_DATA", args.plan.parent/"dataset")
    args.weights = args.weights.absolute()
    if args.device == "cuda":
        args.device = f"cuda:{os.getenv('LOCAL_RANK', 0)}"
    return args


def main():
    args = options()
    if args.stage in ("plan", "all"):
        plan.build(args)
        if args.stage == "plan":
            return
    rows = [json.loads(line) for line in args.plan.read_bytes().splitlines()]
    episodes = plan.groups(rows, args.bench, args.alignment)
    if args.stage in ("probe", "compare"):
        compare(args, rows, episodes, probe=args.stage == "probe")
        return
    if args.stage in ("all", "extract"):
        extract(args, rows)
    if args.stage in ("all", "stats", "verify"):
        cache.finalize(args, episodes, verify=args.stage == "verify")


if __name__ == "__main__":
    main()
