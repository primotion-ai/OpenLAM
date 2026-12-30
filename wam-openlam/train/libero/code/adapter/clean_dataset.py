"""Bind the original LIBERO window reader to aligned OpenLAM labels."""
import hashlib
import json
import os
from pathlib import Path

from dual_la import DualViewLabels, VIEWS
from native_data import NativeDataset
from latent16.cached_video import NumericLiberoDataset, VideoCache
from libero_sft import reader_config
from clean_teacher import verify_contract


class CleanLabels(DualViewLabels):
    def __init__(self, root):
        success = json.loads((root / "_SUCCESS.json").read_bytes())
        self.teacher_step = success["teacher_step"]
        if (success["records"] != 3386 or type(self.teacher_step) is not int
                or self.teacher_step < 0):
            raise ValueError("Incomplete LIBERO labels or invalid teacher step")
        self.signature = success["contract_sha256"]
        for rank in range(16):
            contract = json.loads((root / f"contract_rank_{rank}.json").read_bytes())
            verify_contract(contract, self.signature)
        self.paths = {}
        for path in (root / "receipts").glob("*/*.json"):
            receipt = json.loads(path.read_bytes())
            row = receipt["record"]
            key = (row["variant"], row["episode_id"], row["camera"])
            array = root / "posterior_mean" / path.parent.name / (path.stem + ".npy")
            if (receipt["contract_sha256"] != self.signature or row["gap_frames"] != 1
                    or key in self.paths or Path(receipt["path"]).parts[-3:] != array.parts[-3:]
                    or not array.is_file()):
                raise ValueError(f"Invalid clean teacher receipt: {path}")
            self.paths[key] = array
        if len(self.paths) != 3386:
            raise ValueError("Expected 3386 distinct LIBERO episode/camera records")


class CleanDataset(NativeDataset):
    def __init__(self, cfg):
        self.labels = CleanLabels(Path(cfg.la.teacher_cache))
        self.video_cache = VideoCache(cfg.la.video_cache, 273465)
        self.reader = NumericLiberoDataset(**reader_config())
        alignment = Path(os.environ["LIBERO_LA_ALIGNMENT"]).read_bytes()
        self.mapping = json.loads(alignment)
        digest = hashlib.sha256(alignment).hexdigest() + self.video_cache.signature
        self.normalization_stats_path = self.reader.normalization_stats_path
        meta = Path(cfg.dataloader.dataset_dir) / 'meta'
        # Bind rebuilt numeric semantics and normalization as well as video/LA alignment.
        for path in (meta/'conversion.json', meta/'libero_normalization_stats.npy'):
            digest += hashlib.sha256(path.read_bytes()).hexdigest()
        self.signature = hashlib.sha256(digest.encode()).hexdigest()
        expected = set()
        for row in self.reader._eps_df.itertuples():
            record = self.mapping[str(int(row.episode_index))]
            if record["length"] != int(row.length):
                raise ValueError(f"LIBERO alignment length mismatch at episode {row.episode_index}")
            expected.update((record["variant"], record["episode_id"], camera) for camera in VIEWS)
        if (len(self.mapping) != 1693 or len(self.reader._eps_df) != 1693 or len(self.reader) != 273465
                or expected != self.labels.paths.keys()):
            raise ValueError("Incomplete official LIBERO episode/camera mapping")
