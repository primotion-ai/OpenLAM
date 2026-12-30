"""Build aligned OpenWAM video windows from synchronized EEF58 demonstrations."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from openlam.export import digest

from .dataset import save_episode, under
from .profiles import PROFILES
from .wuji_actions import SLOTS, normalize


def load_array(path):
    return np.load(path, allow_pickle=False, mmap_mode="r")


def fit_actions(episodes):
    rotation = [*range(3, 9), *range(32, 38)]
    result = {}
    for key in ("state", "action"):
        lows, highs = [], []
        for root in episodes:
            x = load_array(root / (key + ".npy"))
            if x.ndim != 2 or x.shape[1] != 58 or len(x) < 33 or not np.isfinite(x).all():
                raise ValueError(f"Need synchronized EEF58 in {root.name}/{key}.npy")
            lows.append(x.min(0))
            highs.append(x.max(0))
        lo = np.min(lows, axis=0).astype(np.float32)
        hi = np.max(highs, axis=0).astype(np.float32)
        lo[rotation] = -1
        hi[rotation] = 1
        result[key + "_min"] = lo
        result[key + "_max"] = hi
    return result


def canvas(rgb, valid, cameras):
    from openwam.dataloader.transforms.multiview import assemble_multiview_layout
    from PIL import Image

    images = {c: Image.fromarray(rgb[i]) for i, c in enumerate(cameras) if valid[i]}
    if not images:
        raise ValueError("Split segments at gaps without any camera")
    if len(cameras) == 1:
        return images[cameras[0]].resize((320, 384), Image.Resampling.BILINEAR)
    return assemble_multiview_layout(images, list(cameras), 384, 320)


def make_windows(model, frames, valid, proprio, actions, context, cameras, batch):
    from openwam.model.video_backbone.wan import encode

    active = torch.zeros(80, dtype=torch.bool)
    active[SLOTS] = True
    pics = [canvas(x, mask, cameras) for x, mask in zip(frames, valid, strict=True)]
    for start in range(0, len(frames) - 32, batch):
        ids = range(start, min(start + batch, len(frames) - 32))
        videos = torch.cat(
            [
                encode.preprocess_video(
                    [pics[t + k] for k in range(0, 33, 4)],
                    encoder=None,
                    dtype=model.dtype,
                    device=model.device,
                )
                for t in ids
            ]
        )
        encoded = encode.encode_video(videos, vae=model.video_backbone.vae, encoder=None)
        for i, t in enumerate(ids):
            yield dict(
                input_latents=encoded[i].detach().cpu().to(torch.bfloat16),
                actions=torch.from_numpy(actions[t : t + 32]),
                action_is_pad=(~active)[None].expand(32, -1),
                proprio=torch.from_numpy(proprio[t]),
                proprio_mask=active[None],
                context=context,
                video_is_pad=torch.zeros(2, dtype=torch.bool),
            )


@torch.inference_mode()
def run(a):
    from openwam.dataloader.transforms.multiview import format_prompt_for_inference
    from openwam.model.video_backbone.wan import encode

    from .policy import load

    spec = PROFILES[a.profile]
    source = json.loads(a.manifest.read_text())
    if source["cameras"] != list(spec.cameras):
        raise ValueError("Wrong camera order")
    records = [
        under(a.manifest.parent, Path(r["path"]) / "rgb.npy").parent
        for r in source["episodes"]
        if r["split"] == "train"
    ]
    if not records or len(set(records)) != len(records):
        raise ValueError("Need unique training segments")
    stats = fit_actions(records)
    model, _ = load(
        a.foundation,
        a.profile,
        foundation=True,
        baseline=True,
        device=a.device,
        with_tokenizer=True,
    )
    prompt = format_prompt_for_inference(source["prompt"])
    vb = model.video_backbone
    a.output.mkdir(parents=True, exist_ok=False)
    np.savez(a.output / "normalization.npz", **stats)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=model.device.type == "cuda"):
        ctx, lens = encode.encode_text(
            [prompt], tokenizer=vb._tokenizer, text_encoder=vb.text_encoder, device=model.device
        )
        context = ctx[0, : int(lens[0])].detach().cpu().contiguous()
        episodes = []
        for i, root in enumerate(records):
            rgb = root / "rgb.npy"
            frames = load_array(rgb)
            if (
                frames.dtype != np.uint8
                or frames.ndim != 5
                or frames.shape[1] != len(spec.cameras)
                or frames.shape[-1] != 3
                or len(frames) < 33
            ):
                raise ValueError("Expected uint8 [T,V,H,W,3], T >= 33")
            valid = load_array(root / "available.npy")
            if valid.shape != frames.shape[:2] or valid.dtype != np.bool_:
                raise ValueError("Expected bool [T,V] availability")
            state = normalize(load_array(root / "state.npy"), stats, "state")
            actions = normalize(load_array(root / "action.npy"), stats, "action")
            if not len(state) == len(actions) == len(frames):
                raise ValueError("Inconsistent segment lengths")
            sha = digest(rgb)
            windows = make_windows(
                model, frames, valid, state, actions, context, spec.cameras, a.batch_size
            )
            file = f"native/{i}.safetensors"
            save_episode(
                a.output / file,
                windows,
                range(len(frames) - 32),
                profile=a.profile,
                episode_sha256=sha,
            )
            row = {
                "split": "train",
                "file": file,
                "camera_availability_sha256": digest(root / "available.npy"),
                "source_index_sha256": digest(root / "frame_index.npy"),
            }
            row["labels"] = f"labels/{i}.npz"
            episodes.append(row)
            if i == 0:
                active = torch.zeros(80, dtype=torch.bool)
                active[SLOTS] = True
                save_file(
                    dict(
                        picture=torch.from_numpy(
                            np.array(canvas(frames[0], valid[0], spec.cameras))
                        ),
                        context=context,
                        proprio=torch.from_numpy(state[0]),
                        active=active,
                        cameras=torch.tensor(valid[0].copy()),
                    ),
                    str(a.output / "example.safetensors"),
                )
            print("Cached episode", i, "windows", len(frames) - 32, flush=True)
        result = {
            "episodes": episodes,
            "formatted_prompt": prompt,
            "normalization_sha256": digest(a.output / "normalization.npz"),
        }
        (a.output / "manifest.json").write_text(json.dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=PROFILES, required=True)
    for k in ("manifest", "foundation", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.batch_size < 1:
        p.error("Need positive encoding batch size")
    run(a)


if __name__ == "__main__":
    main()
