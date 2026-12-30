"""Read the original, unaugmented camera stream. Never pair across episodes."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

VIEWS = {
    "libero": ("observation.images.image", "observation.images.wrist_image"),
    "robotwin": ("cam_head", "cam_left_wrist", "cam_right_wrist", "cam_third_view"),
    "vlabench": ("image", "wrist_image", "second_image"),
}
N_SHARDS = {"libero": 16, "robotwin": 16, "vlabench": 8}
COUNTS = {"libero": (1693, 271772), "robotwin": (2500, 546393), "vlabench": (5000, 570101)}
FPS = {"libero": 20, "robotwin": 15, "vlabench": 10}
REPAIR = "goal_episode_000082_wrist_ffv1.mkv"
WRIST = ("libero_goal_no_noops_1.0.0_lerobot", 82, VIEWS["libero"][1])


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def publish(path, payload, *, replace=False):
    """Readers see only complete files. Concurrent plan/contract writers must agree."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            if isinstance(payload, np.ndarray):
                np.save(f, payload, allow_pickle=False)
            else:
                if not isinstance(payload, bytes):
                    payload = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode()
                f.write(payload)
            f.flush()
            if replace:
                os.replace(tmp, path)
            else:
                try:
                    os.link(tmp, path)
                except FileExistsError:
                    if digest(tmp) != digest(path):
                        raise ValueError(f"Conflicting artifact, use a fresh output directory: {path}")
        finally:
            tmp.unlink(missing_ok=True)


def source_stat(path):
    st = path.stat()
    return dict(size=st.st_size, mtime_ns=st.st_mtime_ns, ctime_ns=st.st_ctime_ns)


def key(row):
    return row["variant"], row["episode_id"], row["camera"]


def locate(row, raw, repair):
    """Keep legacy plan paths in the cache identity, relocating only the physical read."""
    saved = Path(row["path"])
    if row["suite"] == "robotwin":
        suffix = Path(row["task"]) / "aloha_agilex/data" / saved.name
        if len(suffix.parts) != 4 or saved.parts[-4:] != suffix.parts:
            raise ValueError(f"Unexpected RoboTwin path: {saved}")
    elif key(row) == WRIST and "source_recovery" in row:
        return repair
    else:
        # LeRobot v2: videos/chunk/camera/episode. v3: videos/camera/chunk/file.
        suffix = Path(*saved.parts[-4:])
        camera_pos = 2 if row["suite"] == "libero" else 1
        if len(suffix.parts) != 4 or suffix.parts[0] != "videos" or suffix.parts[camera_pos] != row["camera"]:
            raise ValueError(f"Unexpected video path: {saved}")
        if row["suite"] == "libero":
            suffix = Path(row["variant"]) / suffix
    if suffix.is_absolute() or ".." in suffix.parts:
        raise ValueError(f"Invalid plan path: {suffix}")
    return raw / suffix


def video_frames(path, row, count):
    import av
    fps, start = row["fps"], row["start_seconds"]
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.codec_context.thread_count = 2
        if start:
            container.seek(int(start / stream.time_base), stream=stream, backward=True)
        i = 0
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError(f"Missing PTS: {path}")
            t = float(frame.pts * frame.time_base)
            if t < start - 0.25 / fps:
                continue
            if abs(t - start - i / fps) > 0.25 / fps:
                raise ValueError(f"Off-grid frame {i} at {t} in {path}")
            yield frame.to_ndarray(format="rgb24")
            i += 1
            if i == count:
                return
    raise ValueError(f"Truncated video: {path} ({i}/{count})")


def frames(path, row, count):
    if row["format"] == "video":
        yield from video_frames(path, row, count)
    elif row["format"] == "hdf5_jpeg":
        import h5py
        from robotwin.code.benchmarks.robotwin.video_cache.official_image_codec import decode_image_bit
        with h5py.File(path, "r") as f:
            data = f[row["image_key"]]
            if len(data) != row["length"]:
                raise ValueError(f"Unexpected HDF5 camera length: {path}")
            for i in range(count):
                yield decode_image_bit(data[i])
    else:
        raise ValueError(f"Unsupported input format: {row['format']}")


def pairs(path, row, chunk=32, limit=None):
    import torch
    from openlam.label import resize_rgb
    before = source_stat(path)
    if before != row["source_stat"]:
        raise ValueError(f"Source changed since planning: {path}. Rebuild plan for a new copy.")
    n = row["length"] - 1
    if limit is not None:
        n = min(limit, n)
    iterator = frames(path, row, n + 1)
    previous = next(iterator)
    for pos in range(0, n, chunk):
        rgb = [previous]
        for _ in range(min(chunk, n - pos)):
            rgb.append(next(iterator))
        previous = rgb[-1]
        x = resize_rgb(np.stack(rgb))
        yield pos, torch.stack((x[:-1], x[1:]), dim=1)
    iterator.close()
    if before != source_stat(path):
        raise ValueError(f"Changed during decode: {path}")
