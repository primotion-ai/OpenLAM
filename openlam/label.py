"""One episode at a time. Cameras are never pooled or silently reordered."""

import json
import re
from pathlib import Path

import numpy as np
import torch

from .export import digest
from .inference import encode_views


def teacher_identity(directory):
    """Bind the cache to the entire sharded export, including its config and index.

    Authenticate SHA256SUMS separately. The encoder loader checks the listed files
    once when a new label is required, even for multi-episode broadcasts.
    """
    directory = Path(directory)
    sums = directory / "SHA256SUMS"
    names = set()
    for line in sums.read_text().splitlines():
        value, name = line.split("  ", 1)
        if name in names or Path(name).name != name or not re.fullmatch("[0-9a-f]{64}", value):
            raise ValueError("Invalid teacher checksum list")
        names.add(name)
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    required = {"config.json", "model.safetensors.index.json", *index["weight_map"].values()}
    if names != required or len(names) < 3:
        raise ValueError("Teacher checksum list does not match the sharded export")
    config = json.loads((directory / "config.json").read_text())
    if config.get("architecture") != "OpenLAM":
        raise ValueError("Expected an OpenLAM teacher")
    return {"tier": config["tier"], "step": config["step"], "sha256": digest(sums)}


def resize_rgb(frames):
    """Transform uint8 NHWC to teacher RGB. Keep interpolation in float32."""
    import torch.nn.functional as F

    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError("Expected uint8 RGB frames [N,H,W,3]")
    x = torch.from_numpy(np.ascontiguousarray(frames).copy()).permute(0, 3, 1, 2).float() / 255.0
    if x.shape[-2:] != (224, 224):
        x = F.interpolate(
            x, (224, 224), mode="bicubic", align_corners=False, antialias=True
        ).clamp_(0, 1)
    return x


def episode_labels(model, frames, cameras, *, available=None, frame_index=None, batch_size=8):
    """Encode adjacent frames with an explicit [transition,view] validity mask."""
    if (
        batch_size < 1
        or not cameras
        or len(set(cameras)) != len(cameras)
        or any(not c.strip() for c in cameras)
    ):
        raise ValueError("Specify a positive batch and ordered, unique camera names")
    if (
        frames.dtype != np.uint8
        or frames.ndim != 5
        or frames.shape[1] != len(cameras)
        or frames.shape[-1] != 3
        or len(frames) < 2
    ):
        raise ValueError("Expected an episode of at least two frames: uint8 [T,V,H,W,3]")
    if available is None:
        available = np.ones(frames.shape[:2], dtype=bool)
    if available.dtype != np.bool_ or available.shape != frames.shape[:2]:
        raise ValueError("Use bool [T,V] camera availability")
    valid = available[:-1] & available[1:]
    if frame_index is not None:
        if frame_index.shape != available.shape or frame_index.dtype.kind not in "iu":
            raise ValueError("Expected integer source-frame indices [T,V]")
        valid &= frame_index[1:] > frame_index[:-1]
    labels = np.zeros((*valid.shape, 7, 1024), np.float32)
    device = next(model.parameters()).device
    for start in range(0, len(valid), batch_size):
        stop = min(start + batch_size, len(valid))
        source = frames[start : stop + 1]
        x = resize_rgb(source.reshape(-1, *source.shape[2:])).reshape(
            len(source), len(cameras), 3, 224, 224
        )
        rgb = torch.stack((x[:-1], x[1:]), dim=2).to(device)
        raw = encode_views(model, rgb).cpu().numpy()
        keep = valid[start:stop]
        if not np.isfinite(raw[keep]).all():
            raise FloatingPointError(f"Non-finite labels in transition range [{start}, {stop})")
        labels[start:stop] = np.where(keep[..., None, None], raw, 0)
    return labels, valid


def window(labels, valid, start, horizon):
    """Pad only unavailable LA transitions. The policy owns its separate action mask."""
    if (
        start < 0
        or start > len(labels)
        or horizon < 1
        or labels.shape != (*valid.shape, 7, 1024)
        or valid.ndim != 2
        or valid.dtype != np.bool_
    ):
        raise ValueError("Invalid window or inconsistent labels")
    values = np.zeros((horizon, *labels.shape[1:]), np.float32)
    mask = np.zeros((horizon, valid.shape[1]), bool)
    n = min(horizon, len(labels) - start)
    mask[:n] = valid[start : start + n]
    values[:n] = np.where(mask[:n, ..., None, None], labels[start : start + n], 0)
    return values, mask


def write_labels(
    path,
    labels,
    valid,
    cameras,
    *,
    teacher,
    episode_sha256,
    availability_sha256="",
    frame_index_sha256="",
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as file:
        np.savez(
            file,
            labels=labels,
            valid=valid,
            cameras=np.array(cameras),
            tier=teacher["tier"],
            step=teacher["step"],
            weights_sha256=teacher["sha256"],
            episode_sha256=episode_sha256,
            availability_sha256=availability_sha256,
            frame_index_sha256=frame_index_sha256,
        )
