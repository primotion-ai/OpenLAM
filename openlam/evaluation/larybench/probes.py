"""Isolate the official LARY probe and parse its native metrics."""
import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from .protocol import PLAN, TASKS


def finite(value, maximum=None):
    number = float(value)
    if not math.isfinite(number) or number < 0 or (maximum is not None and number > maximum):
        raise ValueError(value)
    return number


def read_native_scores(logroot, name, ds, epochs_seen):
    task = TASKS[ds]
    if "classes" in task:
        folder = logroot / "classification" / ds / name
        with (folder / "log_r0.csv").open(newline="") as f:
            curve = list(csv.DictReader(f))
        if [int(row["epoch"]) for row in curve] != list(range(1, 21)):
            raise ValueError("Incomplete classification epoch log")
        counts = json.loads((folder / "confusion_matrix.json").read_text())["confusion_matrix"]
        classes = task["classes"]
        if len(counts) != classes or any(len(row) != classes for row in counts):
            raise ValueError("Invalid native confusion matrix")
        if any(type(n) is not int or n < 0 for row in counts for n in row):
            raise ValueError("Invalid native confusion-matrix counts")
        indexed = task["rows"]["val"]
        # The pinned LA loader drops each rank's incomplete batch. Its
        # DistributedSampler first pads to a multiple of the world size.
        ranks = PLAN["classification_gpus"]
        batch = PLAN["batch_per_gpu"]
        per_rank = (indexed + ranks - 1) // ranks
        scored = per_rank // batch * batch * ranks
        observed = sum(map(sum, counts))
        if scored <= 0 or scored > indexed or observed != scored:
            raise ValueError(
                f"Unexpected {ds} validation coverage: {observed} confusion-matrix "
                f"entries, {scored} expected scores, {indexed} indexed rows"
            )
        return {
            "top1_percent": finite(curve[-1]["val_acc"], 100),
            "epoch": 20,
            "best_epoch_top1_percent": max(finite(r["val_acc"], 100) for r in curve),
            "indexed_validation_rows": indexed,
            "validation_rows": scored,
            "unscored_validation_rows": indexed - scored,
            "native_confusion_matrix_rows": observed,
        }
    folder = logroot / "regression/logs" / f"{ds}_{task['stride']}_{name}_mlp_absolute"
    if epochs_seen != list(range(1, 21)) or not (folder / "best_model.pth").is_file():
        raise ValueError("Missing regression epoch or selected probe weights")
    with (folder / "best_result.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1 or not 1 <= int(rows[0]["best_epoch"]) <= 20:
        raise ValueError("Invalid native regression result")
    row = rows[0]
    scores = {"best_epoch": int(row["best_epoch"]), "val_seen_mse": finite(row["val_seen_mse"])}
    if "unseen" in task["splits"]:
        scores["val_unseen_mse"] = finite(row["val_unseen_mse"])
    return scores


def prepare_native_project(project: Path, reference: Path) -> None:
    """Build the same private upstream source tree for the import check and the probe."""
    project.mkdir()
    # classify preflight uses __file__.resolve(), so copy the CLI, not a symlink to it.
    for package in ("lary", "utils", "classification", "regression", "configs", "registry"):
        shutil.copytree(reference / package, project / package, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (project / "get_latent_action").mkdir()
    for filename in ("__init__.py", "utils.py"):
        shutil.copy2(reference / "get_latent_action" / filename, project / "get_latent_action" / filename)
    # The pinned classifier imports the parameter printer under its historical name.
    # Use the same one-line forwarding module as the previous working LARY release.
    alias = project / "utils" / "model_utils.py"
    if not alias.exists():
        alias.write_bytes(b"from get_latent_action.utils import print_model_params\n")


def run(project: Path, media: Path, ds: str, name: str):
    task = TASKS[ds]
    flags = ["--model", name, "--dataset", ds, "--batch-size", str(PLAN["batch_per_gpu"])]
    if "classes" in task:
        mode = "classify"
        devices = ",".join(map(str, range(PLAN["classification_gpus"])))
        flags += ["--dim", "1024", "--classes", str(task["classes"]), "--gpus", devices]
    else:
        mode = "regress"
        flags += ["--stride", str(task["stride"]), "--model-type", "mlp",
                  "--action-mode", "absolute", "--epochs", "20", "--action-data-root", str(media)]
        if ds in {"robocoin", "agibotbeta"}:
            flags += ["--global-stats-json", str(Path(__file__).parent / "stats" / f"{ds}.json")]
    out = project.parent
    logroot = out / "native"
    env = dict(os.environ, LARY_ROOT=str(project), DATA_DIR=str(media), LARY_LOG_DIR=str(logroot),
               LARY_LA_DIR=str(out), MODEL_DIR=str(out / "models"), WANDB_MODE="disabled",
               WANDB_DIR=str(out), MPLBACKEND="Agg", PYTHONPATH=str(project))
    command = [sys.executable, "-Bu", "-m", "lary.cli", mode, *flags]
    epochs = []
    pattern = re.compile(r"Epoch (\d+) \| Train Loss:")
    with (out / "probe.log").open("x", buffering=1) as log, subprocess.Popen(
            command, cwd=project, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors="replace") as process:
        for line in process.stdout:
            log.write(line)
            found = pattern.search(line)
            if found:
                epochs.append(int(found.group(1)))
        if process.wait():
            raise RuntimeError(f"Probe failed. See {log.name}")
    return read_native_scores(logroot, name, ds, epochs)
