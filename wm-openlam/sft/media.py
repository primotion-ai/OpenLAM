"""Read contiguous visual transitions and native commands on a common frame clock."""

import io
import json
import struct
import tarfile
import zipfile
from contextlib import ExitStack

import numpy as np
from PIL import Image

KEYS = "WASDIJKL"
WIDTHS = {"abot": 8, "nuscenes": 6, "rt1": 7}


def fields(data):
    """Length-delimited TF Example fields used by the RT-1 reader."""
    data = memoryview(data)
    pos = 0

    def varint():
        nonlocal pos
        value = 0
        for shift in range(0, 70, 7):
            byte = data[pos]
            pos += 1
            value |= (byte & 127) << shift
            if byte < 128:
                return value
        raise ValueError("Invalid TF Example varint")

    while pos < len(data):
        tag = varint()
        size = varint()
        if tag % 8 != 2 or pos + size > len(data):
            raise ValueError("Invalid RT-1 TF Example field")
        yield tag >> 3, data[pos : pos + size]
        pos += size


def resize(im, side):
    return np.array(im.convert("RGB").resize((side, side), Image.Resampling.BICUBIC))


def rt1(path, offset, ids, side):
    with path.open("rb") as f:
        f.seek(offset)
        length, _ = struct.unpack("<QI", f.read(12))
        record = f.read(length)
        if len(record) != length or len(f.read(4)) != 4:
            raise ValueError(f"Truncated record {path}@{offset}")
    features = {}
    for _, entry in fields(dict(fields(record))[1]):
        pair = dict(fields(entry))
        features[bytes(pair[1]).decode()] = pair[2]

    def values(name, kind):
        return fields(dict(fields(features[name]))[kind])

    pics = [v for _, v in values("steps/observation/image", 1)]
    frames = [resize(Image.open(io.BytesIO(pics[i])), side) for i in ids]
    parts = []
    for key, w in [
        ("world_vector", 3),
        ("rotation_delta", 3),
        ("gripper_closedness_action", 1),
    ]:
        raw = dict(values("steps/action/" + key, 2))[1]
        arr = np.frombuffer(raw, dtype="<f4").reshape(-1, w)
        if len(arr) != len(pics):
            raise ValueError("Unaligned RT-1 image/action sequence")
        parts.append(arr[ids[:-1]])  # RLDS action at observation t drives t -> t+1.
    return np.stack(frames), np.concatenate(parts, axis=1)


def drive(seq, root, side):
    from scipy.spatial.transform import Rotation

    img = []
    for _, rel, _ in seq:
        with Image.open(root / rel) as im:
            img.append(resize(im, side))
    p = np.array([v[2] for v in seq])
    rot = Rotation.from_quat(p[:, [4, 5, 6, 3]])  # nuScenes stores w,x,y,z.
    delta_xyz = rot[:-1].inv().apply(np.diff(p[:, :3], axis=0))
    delta_rot = (rot[:-1].inv() * rot[1:]).as_rotvec()
    return np.stack(img), np.concatenate((delta_xyz, delta_rot), axis=1).astype(
        "float32"
    )


def movie(row, root, count, side, rng):
    import av

    path = root / row["path"]
    with ExitStack() as stack:
        media = str(path)
        if "member" in row:
            z = stack.enter_context(zipfile.ZipFile(path))
            media = io.BytesIO(z.read(row["member"]))
        cont = stack.enter_context(av.open(media))
        track = cont.streams.video[0]
        rate = float(track.average_rate)
        length = track.frames or int(track.duration * track.time_base * rate)
        offsets = np.rint(np.arange(count) * max(1, rate / 16)).astype(int)
        if length <= offsets[-1]:
            raise ValueError(
                f"Clip too short for {count} frames: {path} {row.get('member', '')}"
            )
        origin = track.start_time or 0
        tick = float(track.time_base)

        def decode_ids(ids):
            cont.seek(origin + int(ids[0] / rate / tick), stream=track, backward=True)
            images = []
            for frame in cont.decode(track):
                index = round((frame.pts - origin) * tick * rate)
                while len(images) < count and index >= ids[len(images)]:
                    images.append(resize(frame.to_image(), side))
                if len(images) == count:
                    break
            return images

        draw_state = rng.bit_generator.state
        ids = offsets + rng.integers(0, length - offsets[-1])
        images = decode_ids(ids)
        if len(images) < count and row["source"] in {"mira93k", "sekai"}:
            # Some MP4 headers count frames beyond the last decodable timestamp.
            cont.seek(origin, stream=track, backward=True)
            last_index = max(
                (round((frame.pts - origin) * tick * rate) for frame in cont.decode(track)),
                default=-1,
            )
            if offsets[-1] <= last_index < ids[-1]:
                local_rng = np.random.default_rng()
                local_rng.bit_generator.state = draw_state
                actual_length = last_index + 1
                corrected = offsets + local_rng.integers(0, actual_length - offsets[-1])
                images = decode_ids(corrected)
                print(json.dumps(dict(event="corrected_video_length", source=row["source"],
                                      clip=row.get("member", row["path"]), header_length=int(length),
                                      decoded_length=actual_length, original_start=int(ids[0]),
                                      corrected_start=int(corrected[0]), frames_decoded=len(images))), flush=True)
        if len(images) != count:
            raise ValueError(f"Video ended before sampled window: {row}")
    cmd = None
    if row["source"] == "abot":
        with tarfile.open(root / row["ann"]) as t:
            actions = json.load(t.extractfile("action.json"))
        if abs(actions["fps"] - rate) > 0.1 or len(actions["frames"]) != length:
            raise ValueError(f"ABot clocks disagree for {path}")
        # Native command on the frame the sampled transition arrives at.
        cmd = np.array(
            [[actions["frames"][i]["keys"][k] for k in KEYS] for i in ids[1:]],
            dtype="float32",
        )
    return np.stack(images), cmd


def read(row, root, count, side, rng):
    src = row["source"]
    if src in {"mira93k", "sekai", "abot", "gameplay_rgb"}:
        return movie(row, root, count, side, rng)
    start = rng.integers(0, row["length"] - count + 1)
    if src == "navigation_rgb":
        # UniWM indexes original frames by number; TAR member order can be lexical.
        frames = []
        with (root / row["path"]).open("rb") as archive:
            for index in range(start, start + count):
                number, offset, size = row["image_offsets"][index]
                if number != index or offset < 0 or size <= 0:
                    raise ValueError(f"Invalid navigation frame {row['trajectory']}:{index}")
                archive.seek(offset)
                data = archive.read(size)
                if len(data) != size:
                    raise ValueError(f"Truncated navigation frame {row['trajectory']}:{index}")
                with Image.open(io.BytesIO(data)) as im:
                    frames.append(resize(im, side))
        return np.stack(frames), None
    ids = np.arange(start, start + count)
    if src == "rt1":
        return rt1(root / row["path"], row["offset"], ids, side)
    if src == "nuscenes":
        return drive(row["sequence"][start : start + count], root, side)
    if src != "oxe":
        raise ValueError(src)
    x = np.load(root / row["path"], mmap_mode="r", allow_pickle=False)[
        start : start + count
    ]
    if (
        x.dtype != np.float32
        or x.shape[1:] != (3, 256, 256)
        or not np.isfinite(x).all()
    ):
        raise ValueError(f"Invalid OXE RGB at {row['path']}")
    # Preserve native float RGB, including bicubic clamp, without a uint8 round trip.
    if side != 256:
        raise ValueError("Converted OXE training uses 256px")
    return x.clip(0, 1).transpose(0, 2, 3, 1), None
