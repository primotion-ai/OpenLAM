"""Fit clean LA coordinates once, from unique real training transitions on shared storage."""
import fcntl
import json
import os
from pathlib import Path
import sys
import time
from tempfile import NamedTemporaryFile

from la_data import LabelCache
from openwam.model.latent_action.normalization import checksum, fit, validate
from openwam.model.latent_action.layout import ViewLayout


def stats_path():
    return Path(os.environ["OPENWAM_RUN_ROOT"]) / "la_normalization.json"


def prepare(cache, reader, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            data = json.loads(path.read_text())
            validate(data, cache.signature, getattr(cache, "layout", ViewLayout()))
        else:
            available = len(os.sched_getaffinity(0))
            requested = int(os.environ.get("OPENWAM_LA_STATS_WORKERS", available))
            if requested < 1:
                raise ValueError("OPENWAM_LA_STATS_WORKERS must be positive")
            workers = min(requested, available, len(reader.rows))
            print(f"Fitting LA statistics on {len(reader.rows)} episodes with {workers} workers", flush=True)
            start, cpu = time.monotonic(), time.process_time()
            data = fit(cache, reader.rows, getattr(cache, "layout", ViewLayout()), workers=workers)
            elapsed = time.monotonic() - start
            cores = (time.process_time() - cpu) / elapsed
            print(f"LA statistics fitted in {elapsed:.1f}s, mean active CPU cores {cores:.1f}", flush=True)
            data["sha256"] = checksum(data)
            with NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
                json.dump(data, tmp, indent=2, allow_nan=False)
            os.replace(tmp.name, path)
    return data


def training_cache():
    sys.path.insert(0, str(Path(os.environ["DEXJOCO_BASE_ROOT"]) / "scripts"))
    from dataset_native80 import Native80Reader

    reader = Native80Reader(os.environ["DEXJOCO_PREPARED_ROOT"], "train", 1)
    labels = Path(os.environ["DEXJOCO_LA_LABELS"])
    from policy_config import composed_policy_config
    cfg = composed_policy_config(os.environ.get("OPENWAM_LA_PRESET", "dexjocox-la2048-clean50k-x0-bs1024"))
    cache = LabelCache(labels, reader, ViewLayout(cfg.la.cameras), allow_receipts=True)
    return cache, reader


if __name__ == "__main__":
    cache, reader = training_cache()
    saved = prepare(cache, reader, stats_path())
    print("LA normalization:", saved["mode"], "mean", saved["mean"], "std", saved["std"],
          "manifest", cache.signature, flush=True)
