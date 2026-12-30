"""Sequential episode decoding with the original CPU RGB resize contract."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def teacher_rgb(images: list[np.ndarray], image_size: int = 224, device: str = "cpu") -> np.ndarray:
    """B0 native float RGB → bicubic/antialias → clamp, with no augmentation."""
    import torch
    import torch.nn.functional as functional

    value = (
        torch.stack(
            [torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1) for image in images]
        ).to(device=device, dtype=torch.float32)
        / 255
    )
    value = functional.interpolate(
        value, size=(image_size, image_size), mode="bicubic", align_corners=False, antialias=True
    ).clamp(0, 1)
    return value.cpu().numpy()


def episode_rgb(spec: dict, length: int, *, chunk_frames: int = 32) -> np.ndarray:
    """Decode exactly ``length`` consecutive 20 Hz observations, then resize on CPU."""
    import av

    path = Path(spec["path"])
    stat = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (spec["bytes"], spec["mtime_ns"]):
        raise ValueError(f"Source video changed: {path}")
    output = np.empty((length, 3, 224, 224), dtype=np.float32)
    first_seconds = spec["offset_seconds"]
    count, pending = 0, []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        container.seek(int(first_seconds / stream.time_base), stream=stream, backward=True)
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError("Missing video timestamp")
            seconds = float(frame.pts * stream.time_base)
            expected = first_seconds + count / 20
            if seconds < expected - 1e-4:
                continue
            if abs(seconds - expected) > 1e-4:
                raise ValueError(f"Non-contiguous 20 Hz video: {path}: {seconds} != {expected}")
            bgr = frame.to_ndarray(format="bgr24")
            pending.append(np.ascontiguousarray(bgr[:, :, ::-1]))
            count += 1
            if len(pending) == chunk_frames or count == length:
                output[count - len(pending) : count] = teacher_rgb(pending)
                pending.clear()
            if count == length:
                break
    if count != length:
        raise ValueError(f"Short source video: {path}: {count}/{length}")
    return output
