"""LIBERO input and objective for the OW20 trainer."""
import json
import os
from pathlib import Path
import sys

import yaml

OFFICIAL = Path(os.environ["OPENWAM_MAIN"])


def reader_config():
    cfg = yaml.safe_load((OFFICIAL / "configs/dataloader/libero.yaml").read_text())
    if cfg.pop("type") != "libero":
        raise ValueError("Expected official LIBERO reader")
    cfg["dataset_dir"] = os.environ["LIBERO_DATA_ROOT"]
    meta = Path(cfg["dataset_dir"]) / "meta"
    info = json.loads((meta / "info.json").read_text())
    conversion = json.loads((meta / "conversion.json").read_text())
    if (info["total_episodes"], info["total_frames"], conversion["output_representation"]) != (1693, 273465, "native_delta_eef10"):
        raise ValueError("Unexpected LIBERO release")
    return cfg


