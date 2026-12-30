"""Ordered LARYBench samples, native actions and the 14B projected readout."""
from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np
import torch

from openlam.inference import action_vectors
from openlam.models.blocks import patchify

from .protocol import PLAN, TASKS


def media_path(media, ds, split, row, key):
    rel = Path(row[key])
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise ValueError(f"Invalid source path {rel}")
    if key == "video_path":
        source = rel.parts[0]
        if source in PLAN["nested"]:
            rel = Path(source) / rel
        elif source not in PLAN["direct"]:
            raise ValueError(f"Unknown video source {source}")
        return media / "classification" / rel
    folder = {"calvin": f"calvin/{split}_stride5", "vlabench": "vlabench",
              "agibotbeta": "agibot_45", "robocoin": "robocoin_10"}[ds]
    return media / "regression" / folder / rel


def rgb(image, description):
    import cv2
    if image is None:
        raise ValueError(f"Missing RGB frame: {description}")
    return cv2.cvtColor(cv2.resize(image, (224, 224), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)


def frames_for_row(media, ds, split, row):
    import cv2
    import numpy as np
    if "classes" not in TASKS[ds]:
        paths = [media_path(media, ds, split, row, k) for k in ("src_img", "tgt_img")]
        return np.asarray([rgb(cv2.imread(str(p)), p) for p in paths])
    path = media_path(media, ds, split, row, "video_path")
    ids = [int(n) for n in row["sample_indices"].split(",")]
    if len(ids) != 9 or min(ids) < 0 or ids != sorted(ids):
        raise ValueError(f"Invalid frozen frame indices in {path}")
    frames = {}
    wanted = set(ids)
    cap = cv2.VideoCapture(str(path))
    try:
        for idx in range(ids[-1] + 1):
            if not cap.grab():
                raise ValueError(f"Cannot decode frame {idx}: {path}")
            if idx in wanted:
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError(f"Cannot retrieve frame {idx}: {path}")
                frames[idx] = rgb(frame, path)
    finally:
        cap.release()
    return np.asarray([frames[i] for i in ids])


def pair_tensor(frames):
    """Construct adjacent RGB pairs on the GPU, keeping row and time order."""
    import torch
    if frames.shape[1] == 9:
        frames = torch.stack((frames[:, :-1], frames[:, 1:]), dim=2).flatten(0, 1)
    elif frames.shape[1] != 2:
        raise ValueError(f"Unexpected number of frames: {frames.shape[1]}")
    return frames.permute(0, 1, 4, 2, 3).float().div_(255)


@lru_cache(maxsize=1)
def projection(seed, device):
    rng = np.random.Generator(np.random.PCG64(seed))
    signs = rng.integers(0, 2, (7 * 5760, 1024), dtype=np.int8)
    digest = hashlib.sha256(signs).hexdigest()
    matrix = torch.from_numpy(signs).to(device, torch.float32)
    return matrix.mul_(2).sub_(1).div_(32), digest


def resolve_readout(spec, requested):
    """Select the checkpoint's native representation unless explicitly overridden."""
    native = "mean" if spec.uses_gaussian_actions else "vq"
    if requested in ("auto", native):
        return native
    if requested == "rp1024" and (spec.width, spec.action_tokens) == (5760, 7):
        return requested
    raise ValueError(f"Readout {requested!r} is incompatible with this checkpoint (native: {native})")


@torch.inference_mode()
def encode(model, frames, readout):
    """Two frames give one transition and nine frames give eight."""
    if frames.dtype != torch.uint8 or frames.ndim != 5 or frames.shape[2:] != (224, 224, 3):
        raise ValueError("Expected RGB uint8 [B,T,224,224,3]")
    readout = resolve_readout(model.config.model, readout)
    pairs = pair_tensor(frames)
    with torch.autocast(frames.device.type, dtype=torch.bfloat16, enabled=frames.is_cuda):
        patches = patchify(pairs, model.config.model.patch_size)
        if readout in ("mean", "vq"):
            out = action_vectors(model, patches).float()
        elif readout == "rp1024":
            hidden = model.encode_action_features(patches)
            if hidden.shape[1:] != (1, 7, 5760):
                raise ValueError("The published RP1024 readout requires OpenLAM-14B")
            matrix, _ = projection(20261204, frames.device)
            with torch.autocast(frames.device.type, enabled=False):
                out = (hidden.float().flatten(1) @ matrix)[:, None, :]
        else:
            raise ValueError(readout)
    if not torch.isfinite(out).all():
        raise FloatingPointError("Non-finite feature")
    return out if frames.shape[1] == 2 else out.unflatten(0, (len(frames), 8))
