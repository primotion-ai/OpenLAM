"""Rebuild the three gap-one training inventories from the original releases."""
import hashlib
import io
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .inputs import COUNTS, FPS, VIEWS, WRIST, digest, key, publish, read, source_stat, video_frames

PARQUET_SHA = "b5371dcdd7c1307776ec332423868b9adc690057adea8daccb7b80cf07df38b4"
WRIST_RGB_SHA = "b8b396c41c5b4114a791aa75e42fcf40e09fea9762672dd071821972dd7f8265"


def restore_wrist(parquet, output):
    """Use only the verified wrist PNGs. Preserve native actions, state and time grid."""
    import av
    import pyarrow.parquet as pq
    from PIL import Image

    if not parquet or digest(parquet) != PARQUET_SHA:
        raise ValueError("Provide --repair-video or the pinned episode_000461.parquet via --repair-parquet")
    images = pq.read_table(parquet, columns=["wrist_image"])["wrist_image"].to_pylist()
    if len(images) != 129:
        raise ValueError("Invalid wrist episode")
    buf = io.BytesIO()
    with av.open(buf, "w", format="matroska") as container:
        stream = container.add_stream("ffv1", rate=20)
        stream.width = stream.height = 256
        stream.pix_fmt = "bgr0"
        for i, image in enumerate(images):
            rgb = np.asarray(Image.open(io.BytesIO(image["bytes"])).convert("RGB"))
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = i
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    publish(output, buf.getvalue())


def recover(row, source, args):
    if not args.repair_video.exists():
        restore_wrist(args.repair_parquet, args.repair_video)
    rgb = hashlib.sha256()
    for frame in video_frames(args.repair_video, row, row["length"]):
        rgb.update(frame.tobytes())
    if rgb.hexdigest() != WRIST_RGB_SHA:
        raise ValueError("LIBERO goal 82 wrist pixels differ from the recovered training video")
    row["source_recovery"] = dict(
        original_video=row["path"], original_video_sha256=digest(source),
        repository="physical-intelligence/libero", revision="a4336d589d589045d1c56423ffdf3b88a0e19b1f",
        episode=461, parquet_sha256=PARQUET_SHA,
        transformation="wrist PNG images -> lossless FFV1 RGB, original IPEC 20fps frame grid",
        actions="Original IPEC actions retained, no replacement or normalization",
        reason="Original upstream AV1 rejected at frame105 by strict libaom and libdav1d")
    row.update(path=str(args.repair_video), source_stat=source_stat(args.repair_video))


def lerobot(args, root):
    info_path = root / "meta/info.json"
    info = read(info_path)
    n, fps = info["total_episodes"], float(info["fps"])
    if info["splits"] != {"train": f"0:{n}"} or fps != FPS[args.bench]:
        raise ValueError(f"Expected complete training split and native fps: {info_path}")
    if args.bench == "libero":
        meta = [root / "meta/episodes.jsonl"]
        episodes = [json.loads(line) for line in meta[0].read_bytes().splitlines()]
    else:
        import pyarrow.parquet as pq
        meta = sorted(root.glob("meta/episodes/*/*.parquet"))
        episodes = [r for p in meta for r in pq.read_table(p).to_pylist()]
        episodes.sort(key=lambda r: r["episode_index"])
        audit_vla(args, episodes)
    if (sorted(r["episode_index"] for r in episodes) != list(range(n))
            or sum(r["length"] for r in episodes) != info["total_frames"]):
        raise ValueError(f"Missing episodes or frames in {root}")
    hashes = {str(p): digest(p) for p in [info_path, *meta]}
    for ep in sorted(episodes, key=lambda r: r["episode_index"]):
        i, length = ep["episode_index"], ep["length"]
        for camera in sorted(VIEWS[args.bench]):
            if info["features"][camera]["dtype"] != "video":
                raise ValueError(f"Missing camera {camera}")
            if args.bench == "libero":
                fmt = dict(episode_chunk=i // info["chunks_size"], episode_index=i)
                start = 0.
            else:
                prefix = f"videos/{camera}/"
                fmt = {k: int(ep[prefix+k]) for k in ("chunk_index", "file_index")}
                start, end = (float(ep[prefix+k]) for k in ("from_timestamp", "to_timestamp"))
                if not (0 <= start < end and abs((end-start)*fps-length) < .002
                        and abs(start*fps-round(start*fps)) < .002):
                    raise ValueError(f"Off-grid video interval: {i}/{camera}")
            path = root / info["video_path"].format(video_key=camera, **fmt)
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"Missing video: {path}")
            row = dict(suite=args.bench, variant=root.name, episode_id=i, camera=camera,
                       task=ep.get("source_prefix") or " | ".join(map(str, ep.get("tasks") or [])),
                       split="train", format="video", path=str(path), length=length, fps=fps,
                       start_seconds=start, start_frame=round(start*fps), gap_frames=1,
                       temporal_resampling=False, source_stat=source_stat(path), source_metadata_sha256=hashes)
            if key(row) == WRIST:
                recover(row, path, args)
            yield row


def audit_vla(args, episodes):
    """LeRobot metadata misassigns many parquet shards. Verify physical row IDs."""
    import pyarrow.parquet as pq

    def check(path):
        data = pq.read_table(path, columns=["episode_index", "frame_index", "state", "actions"],
                             use_threads=False)
        for name in ("state", "actions"):
            x = np.asarray(data[name].to_pylist(), dtype=np.float64)
            if (x.shape != (len(data), 7) or not np.isfinite(x).all()
                    or not np.isin(x[:, 6], [0, 1]).all()):
                raise ValueError(f"Invalid {name}: {path}")
        return np.column_stack([data[k].to_numpy() for k in ("episode_index", "frame_index")])

    files = sorted(args.raw.glob("data/chunk-*/file-*.parquet"),
                   key=lambda p: (int(p.parent.name[6:]), int(p.stem[5:])))
    with ThreadPoolExecutor(args.workers) as pool:
        shards = list(pool.map(check, files))
    starts = np.cumsum([0, *map(len, shards)])
    offset = repaired = 0
    for i, ep in enumerate(episodes):
        j = int(np.searchsorted(starts, offset, side="right") - 1)
        n = ep["length"]
        if j >= len(files) or offset+n > starts[j+1]:
            raise ValueError(f"Invalid VLABench shard boundary: {i}")
        ids = shards[j][offset-starts[j]:offset-starts[j]+n]
        if not np.all(ids[:, 0] == i) or not np.array_equal(ids[:, 1], np.arange(n)):
            raise ValueError(f"VLABench frame ID mismatch: {i}")
        repaired += (ep["data/chunk_index"], ep["data/file_index"]) != (
            int(files[j].parent.name[6:]), int(files[j].stem[5:]))
        offset += n
    if offset != starts[-1]:
        raise ValueError("VLABench parquet length mismatch")
    args.audit = dict(shards=len(files), repaired_episode_shard_assignments=int(repaired),
                      all_state_action_values_finite=True, all_episode_frame_ids_verified=True)


def dataset_view(args, rows):
    # The native loader writes action normalizers to meta/. Keep raw inputs immutable.
    view = args.dataset
    if view.resolve() == args.raw.resolve():
        raise ValueError("Choose a separate writable VLABENCH_DATA directory")
    if not view.exists():
        view.mkdir(parents=True)
        for name in ("videos", "data"):
            (view / name).symlink_to(args.raw / name, target_is_directory=True)
        shutil.copytree(args.raw / "meta", view / "meta", ignore=shutil.ignore_patterns("*.npy"))
    for name in ("videos", "data"):
        if not (view / name).samefile(args.raw / name):
            raise ValueError(f"Existing VLABench dataset view points elsewhere: {view}")
    for source in (args.raw / "meta").rglob("*"):
        if source.is_file() and source.suffix != ".npy" and digest(source) != digest(view / source.relative_to(args.raw)):
            raise ValueError(f"Stale dataset view: {source}")
    publish(args.plan.parent / "data_audit.json", dict(
        **args.audit, plan_sha256=digest(args.plan), episodes=len(rows)//3, cameras=VIEWS["vlabench"],
        frames=sum(r["length"] for r in rows)//3, gap1_pairs_all_views=sum(r["length"]-1 for r in rows),
        raw_data_root=str(args.raw), data_root=str(view)))


def robotwin(path):
    import h5py
    task = path.parents[2].name
    stat = source_stat(path)
    with h5py.File(path, "r") as f:
        for camera in VIEWS["robotwin"]:
            name = f"vision/{camera}/colors"
            yield dict(suite="robotwin", variant="clean50", episode_id=f"{task}/{path.stem}",
                       task=task, split="train", format="hdf5_jpeg", image_key=name,
                       image_decoder="XPolicyLab.decode_image_bit", path=str(path), camera=camera,
                       length=len(f[name]), fps=15, gap_frames=1, temporal_resampling=False,
                       source_repo="TianxingChen/RoboTwin2.0",
                       source_revision="3dc3b798668feb99ac61cc9086d84cbcc3d79186", source_stat=stat)


def groups(rows, bench, alignment):
    result = {}
    physical = set()
    for r in rows:
        k = key(r)
        if (r["suite"] != bench or r["split"] != "train" or r["gap_frames"] != 1
                or r["temporal_resampling"] or r["fps"] != FPS[bench] or r["length"] < 2):
            raise ValueError(f"Unexpected plan record: {k}")
        cameras = result.setdefault(k[:2], {})
        location = (r["path"], r.get("image_key"), r.get("start_frame", 0))
        if bench == "robotwin" and (r["image_key"] != f"vision/{k[2]}/colors"
                                    or r["episode_id"] != f"{r['task']}/{Path(r['path']).stem}"):
            raise ValueError(f"Wrong RoboTwin camera or episode: {k}")
        if k[2] in cameras or location in physical:
            raise ValueError(f"Duplicate camera record: {k}")
        physical.add(location)
        cameras[k[2]] = r
    lengths = {}
    for k, cams in result.items():
        if set(cams) != set(VIEWS[bench]) or len({c["length"] for c in cams.values()}) != 1:
            raise ValueError(f"Missing or misaligned views: {k}")
        lengths[k] = next(iter(cams.values()))["length"]
    if (len(result), sum(lengths.values())-len(result)) != COUNTS[bench]:
        raise ValueError(f"Incomplete {bench} training plan")
    if bench == "robotwin":
        if any(len({r["path"] for r in cams.values()}) != 1 for cams in result.values()):
            raise ValueError("RoboTwin cameras must share one HDF5 episode")
    if bench == "libero":
        order = read(alignment)
        expected = {(r["variant"], r["episode_id"]): r["length"] for r in
                    (order[str(i)] for i in range(len(order)))}
        if expected != lengths:
            raise ValueError("Plan differs from the LIBERO training alignment")
        return [result[k] for k in expected]
    return [result[k] for k in sorted(result)]


def build(args):
    if args.bench == "robotwin":
        rows = [r for p in sorted(args.raw.glob("*/aloha_agilex/data/episode_*.hdf5")) for r in robotwin(p)]
    elif args.bench == "libero":
        variants = sorted({r["variant"] for r in read(args.alignment).values()})
        rows = [r for name in variants for r in lerobot(args, args.raw / name)]
    else:
        rows = list(lerobot(args, args.raw))
    if args.path_map:
        src, dst = map(Path, args.path_map)
        def logical(path):
            return str(dst / Path(path).relative_to(src))
        for r in rows:
            r["path"] = logical(r["path"])
            if "source_metadata_sha256" in r:
                r["source_metadata_sha256"] = {logical(k): v for k, v in r["source_metadata_sha256"].items()}
            if "source_recovery" in r:
                recovery = r["source_recovery"]
                recovery["original_video"] = logical(recovery["original_video"])
    groups(rows, args.bench, args.alignment)
    payload = "".join(json.dumps(row, sort_keys=True)+"\n" for row in rows).encode()
    publish(args.plan, payload)
    if args.bench == "vlabench":
        dataset_view(args, rows)
    print(json.dumps(dict(plan=str(args.plan), sha256=digest(args.plan), records=len(rows),
                          pairs=sum(r["length"]-1 for r in rows))), flush=True)
