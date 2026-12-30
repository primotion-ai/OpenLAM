"""Run the six published LARYBench tasks, one dataset and readout per invocation."""
import argparse
import csv
from itertools import islice
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import torch

from openlam.inference import checkpoint_spec, load_model
from .features import PLAN, TASKS, encode, frames_for_row, media_path, resolve_readout
from .probes import prepare_native_project, run


def export_split(model, device, args, split, name, project):
    ds = args.dataset
    task = TASKS[ds]
    classify = "classes" in task
    suffix = "" if classify else f"_{task['stride']}"
    dest = project / "data" / f"{split}_la_{ds}{suffix}_{name}.csv"
    source = args.metadata / f"{ds}_metadata_{split}.csv"
    with source.open(newline="", encoding="utf-8-sig") as inp, dest.open("x", newline="") as output:
        reader = csv.DictReader(inp)
        fields = [key for key in reader.fieldnames if key != "la_path"] + ["la_path"]
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        count = 0
        while rows := list(islice(reader, args.batch)):
            packet = np.stack([frames_for_row(args.media, ds, split, row) for row in rows])
            features = encode(model, torch.as_tensor(packet, device=device), args.readout).cpu().numpy()
            for row, tokens in zip(rows, features, strict=True):
                folder = project.parent / "features" / split / f"{count//1024:05d}"
                folder.mkdir(parents=True, exist_ok=True)
                filename = folder / f"{count%1024:04d}.npz"
                np.savez(filename, tokens=tokens)
                row["la_path"] = str(filename)
                if not classify:
                    for key in ("src_img", "tgt_img"):
                        row[key] = str(media_path(args.media, ds, split, row, key))
                    action = filename.with_suffix(".action.npy")
                    shutil.copyfile(media_path(args.media, ds, split, row, "action"), action)
                    row["action"] = str(action)
                writer.writerow(row)
                count += 1
    if count != task["rows"][split]:
        raise ValueError(f"Unexpected {split} count: {count}")
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "upstream", "metadata", "media", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--dataset", choices=TASKS, required=True)
    p.add_argument("--readout", choices=["auto", "mean", "vq", "rp1024"], default="auto",
                   help="auto selects posterior means for V5 and quantized vectors for VQ")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--features-only", action="store_true")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.batch < 1:
        p.error("Positive batch required")
    a.media = a.media.resolve()
    revision = subprocess.check_output(["git", "-C", str(a.upstream), "rev-parse", "HEAD"],
                                       text=True).strip()
    if revision != PLAN["upstream_commit"]:
        raise ValueError(f"Expected LARYBench {PLAN['upstream_commit']}")
    info = json.loads((a.weights / "config.json").read_bytes())
    spec = checkpoint_spec(info)
    a.readout = resolve_readout(spec, a.readout)
    name = f"openlam_{info['tier'].lower()}_{info['step']}_{a.readout}"
    if (spec.action_tokens, spec.latent_dim) != (7, 1024):
        name += f"_{spec.action_tokens}x{spec.latent_dim}"
    project = a.out.resolve() / "project"
    project.parent.mkdir(parents=True, exist_ok=False)
    prepare_native_project(project, a.upstream.resolve())
    (project / "data").mkdir()
    model = load_model(a.weights, a.device, encoder_only=True)
    counts = {s: export_split(model, a.device, a, s, name, project)
              for s in TASKS[a.dataset]["splits"]}
    del model
    torch.cuda.empty_cache()
    result = dict(dataset=a.dataset, model=name, rows=counts, upstream=revision,
                  manifest=info["source_manifest_sha256"])
    if not a.features_only:
        result.update(run(project, a.media, a.dataset, name))
    (project.parent / "result.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
