"""Use the RoboTwin clean VAE window writer with the main OpenWAM VAE and layout."""
from concurrent.futures import ThreadPoolExecutor
from jitter import contract
import os
from pathlib import Path
import sys

ADAPTER = Path(os.environ["LIBERO_ADAPTER"])
sys.path.insert(0, str(ADAPTER))
from latent_resources import configure_worker
from video_worker import EpisodePrefetch, decoder_initializer, prefetch_batches


def make_video_contract(worker, inputs, root, epoch, dataset, kind, plan):
    if (dataset, kind) != ("robotwin_clean", "video"):
        raise ValueError("This entry prepares RoboTwin VAE caches only")
    code = [Path(worker.__file__), Path(inputs.__file__),
            inputs.LA_SOURCE / "readers.py", inputs.LA_SOURCE / "official_image_codec.py"]
    code.extend(root / relative for relative in (
        "configs/dataloader/robotwin.yaml", "openwam/model/video_backbone/wan/models/vae.py",
        "openwam/dataloader/transforms/multiview.py"))
    code.extend(Path(__file__).with_name(name) for name in ("jitter.py", "video_pixels.py", "video_rt.py"))
    return dict(version=1, dataset=dataset, kind=kind, plan_sha256=worker.file_hash(plan),
                batch_size=512, foundation=inputs.stamp(inputs.FOUNDATION),
                layout=list(inputs.CAMS[dataset][:3]), window=33, video_stride=4, window_stride=1,
                dtype="bfloat16_as_uint16", shape=list(inputs.VIDEO_SHAPE),
                augmentation=contract(epoch), code={p.name: worker.file_hash(p) for p in code})


def main():
    budget = configure_worker()
    import openwam
    root = Path(os.environ["OPENWAM_MAIN"]).resolve()
    if root not in Path(openwam.__file__).resolve().parents:
        raise ImportError(f"OpenWAM imported outside selected main tree: {openwam.__file__}")
    import inputs
    foundation = Path(os.environ["OPENWAM_FOUNDATION"])
    if os.environ.get("ROBOTWIN_VAE_WEIGHTS"):
        inputs.FOUNDATION = Path(os.environ["ROBOTWIN_VAE_WEIGHTS"])
    elif foundation.is_file():
        inputs.FOUNDATION = foundation
    else:
        candidates = sorted(foundation.glob("*.safetensors"))
        if len(candidates) != 1:
            raise ValueError("Set ROBOTWIN_VAE_WEIGHTS to the Foundation safetensors file containing the VAE")
        inputs.FOUNDATION = candidates[0]
    import video_writer as worker
    sys.path.insert(0, str(inputs.LA_SOURCE))
    epoch = int(os.environ["ROBOTWIN_JITTER_EPOCH"])
    if not 0 <= epoch < 5:
        raise ValueError(f"Invalid Color Jitter epoch {epoch}")
    worker.make_contract = lambda dataset, kind, plan: make_video_contract(worker, inputs, root, epoch, dataset, kind, plan)

    # The plan uses source camera names; the canvas takes head, left wrist, right wrist.
    dataset = "robotwin_clean"
    plan = Path(os.environ["ROBOTWIN_PLAN"])
    from data_rt import WINDOWS
    episodes = inputs.groups(dataset, plan)
    jobs = worker.plan_jobs(dataset, "video", episodes)
    if sum(job[1] for job in jobs) != WINDOWS:
        raise ValueError("RoboTwin plan differs from the clean training set")
    # The shared writer also requests the same index; build it once per rank.
    worker.groups = lambda name, path: episodes
    worker.plan_jobs = lambda name, kind, records: jobs
    # A receipt is atomically published after its array. Resume reads its
    # metadata and file size without hashing the entire array a second time.
    def resume_array(path, receipt, shape, dtype):
        import numpy as np
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if (array.shape != shape or array.dtype != dtype
                or Path(path).stat().st_size != array.offset + array.nbytes):
            raise ValueError(f"Cannot resume incompatible cache array {path}")
    worker.verify_array = resume_array
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    mine = worker.shards(jobs, world)[rank]
    receipts = Path(os.environ["ROBOTWIN_VIDEO_CACHE"]) / "receipts"
    prefetch_mib = int(os.environ.get("ROBOTWIN_VIDEO_PREFETCH_MIB", "3072"))
    if prefetch_mib < 1:
        raise ValueError("ROBOTWIN_VIDEO_PREFETCH_MIB must be positive")
    print(f"[RoboTwin video] rank={rank} episodes={len(mine)} decode_workers={budget} "
          f"target_batch=512 prefetch_mib={prefetch_mib}", flush=True)
    with ThreadPoolExecutor(budget, initializer=decoder_initializer(budget)) as decoders, ThreadPoolExecutor(1) as feeder:
        original_batches = worker.batches
        worker.batches = lambda items: prefetch_batches(original_batches(items), feeder)
        worker.VideoInputs = lambda name: EpisodePrefetch(
            inputs.VideoInputs(name), mine, receipts, decoders, budget, prefetch_mib * 1024**2)
        worker.run(dataset, "video")


if __name__ == "__main__":
    main()
