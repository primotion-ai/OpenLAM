"""Lossless sharded safetensors export for trusted OpenLAM DCP inputs."""
import json
import argparse
from pathlib import Path
import time

import torch
import torch.distributed.checkpoint as dcp
from safetensors import safe_open
from safetensors.torch import save_file

from openlam.checkpoint import digest, verify_checkpoint

LIMIT = 3_900_000_000


def groups(sizes):
    """Keep each tensor intact and preserve checkpoint ordering."""
    parts = []
    total = 0
    for key, size in sizes.items():
        if not parts or total + size > LIMIT:
            parts.append([])
            total = 0
        parts[-1].append(key)
        total += size
    return parts


def write_shards(dest, config, parts, fetch):
    """Write only model tensors, then reopen and compare bytes before publishing."""
    temp = dest.with_name(dest.name + ".incomplete")
    if dest.exists() or temp.exists():
        raise FileExistsError(dest)
    temp.mkdir(parents=True)
    weight_map = {}
    total = 0
    numel = 0
    hashes = {}
    for idx, names in enumerate(parts, 1):
        tensors = fetch(names)
        if set(tensors) != set(names):
            raise ValueError("Inconsistent state dict")
        filename = f"model-{idx:05d}-of-{len(parts):05d}.safetensors"
        path = temp / filename
        save_file(tensors, str(path), metadata={"format": "pt"})
        with safe_open(str(path), framework="pt", device="cpu") as saved:
            if set(saved.keys()) != set(names):
                raise ValueError(filename)
            for k in names:
                t = tensors[k]
                if t.dtype != torch.float32 or not torch.isfinite(t).all().item():
                    raise ValueError(k)
                if k in weight_map or not torch.equal(saved.get_tensor(k).view(torch.int32), t.view(torch.int32)):
                    raise ValueError(k)
                total += t.numel() * t.element_size()
                numel += t.numel()
                weight_map[k] = filename
        del tensors, t
        hashes[filename] = digest(path)
        print(time.strftime("%T"), dest.name, filename, len(weight_map), total, flush=True)
    if config.get("parameters", numel) != numel or not weight_map:
        raise ValueError((config, numel))
    config.update(parameters=numel, dtype="float32")
    index = {"metadata": {"total_size": total}, "weight_map": weight_map}
    for name, value in [("config.json", config), ("model.safetensors.index.json", index)]:
        (temp / name).write_text(json.dumps(value, indent=2) + "\n")
        hashes[name] = digest(temp / name)
    (temp / "SHA256SUMS").write_text("".join(f"{v}  {k}\n" for k, v in hashes.items()))
    temp.rename(dest)
    print("Verified", dest.name, numel, len(parts), flush=True)


class CachedReader(dcp.FileSystemReader):
    """Reuse immutable metadata across bounded-memory reads."""
    def read_metadata(self):
        if not hasattr(self, "_cached"):
            self._cached = super().read_metadata()
        return self._cached


def export_lam(src, dest, expected, encoder_only=False):
    """Read only the model component of a trusted distributed training checkpoint."""
    meta = verify_checkpoint(src, expected)
    contract = meta["contract"]
    reader = CachedReader(src / "shards")
    specs = {k[6:]: v for k, v in reader.read_metadata().state_dict_metadata.items()
             if k.startswith("model.")}
    sizes = {k: v.size.numel() * v.properties.dtype.itemsize for k, v in specs.items()}
    if not sizes or sum(sizes.values()) != contract["parameters"] * 4:
        raise ValueError("unexpected model size")
    if encoder_only:
        prefixes = ("backbone.encoder.", "backbone.to_mean.", "backbone.to_logvar.")
        sizes = {k: n for k, n in sizes.items() if k.startswith(prefixes) or k == "backbone.action_latent"}

    def load(names):
        tensors = {k: torch.empty(specs[k].size, dtype=specs[k].properties.dtype) for k in names}
        dcp.load({"model": tensors}, storage_reader=reader, no_dist=True)
        return tensors
    config = {"architecture": "OpenLAM", "model": contract["model"], "tier": contract["tier"],
              "step": meta["total_step"], "parameters": contract["parameters"],
              "source_manifest_sha256": expected}
    if encoder_only:
        config.update(component="encoder", parameters=sum(sizes.values()) // 4)
    write_shards(dest, config, groups(sizes), load)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["lam", "encoder", "wan"])
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--sha256", required=True, help="LAM files.json or Wan joint.pt SHA-256")
    args = parser.parse_args()
    if args.kind in ("lam", "encoder"):
        export_lam(args.source, args.dest, args.sha256, encoder_only=args.kind == "encoder")
        return
    if digest(args.source) != args.sha256:
        raise ValueError("Incorrect checkpoint")
    checkpoint = torch.load(args.source, weights_only=True, map_location="cpu", mmap=True)
    from wan_openlam.sft.media import WIDTHS
    state = checkpoint["model"]
    recipe = checkpoint["contract"]["config"]
    # Older joint checkpoints predate per-head optimizer tracking.
    heads = checkpoint.get("native_heads")
    if heads is None:
        heads = sorted(set(recipe.get("mix", ("rt1", "nuscenes"))) & WIDTHS.keys())
    config = {"architecture": "PackedWan", "step": checkpoint["step"],
              "variant": "main" if recipe["latent_condition"] else "ablation-a",
              "source_sha256": args.sha256, "frames": recipe["frames"], "size": recipe["size"],
              "teacher": checkpoint.get("teacher", "OpenLAM-14B"), "native_heads": heads,
              "base_model": "Wan-AI/Wan2.2-TI2V-5B",
              "base_revision": "921dbaf3f1674a56f47e83fb80a34bac8a8f203e",
              "action_tokens": 7, "latent_dim": 1024}
    sizes = {k: t.numel() * t.element_size() for k, t in state.items()}
    write_shards(args.dest, config, groups(sizes), lambda names: {k: state[k] for k in names})


if __name__ == "__main__":
    main()
