"""Episode identities, frame sampling and exact multiview inputs for each benchmark."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import os
HERE = Path(__file__).resolve().parent
LA_SOURCE = HERE
FOUNDATION = None  # bound to the selected Foundation by video_rt
VIDEO_SHAPE = (48, 3, 24, 20)
CAMS = {"libero": ("observation.images.image", "observation.images.wrist_image"),
        "robotwin_clean": ("cam_head", "cam_left_wrist", "cam_right_wrist", "cam_third_view")}


def groups(dataset, path):
    episodes = defaultdict(dict)
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if (r["suite"] != ("robotwin" if dataset == "robotwin_clean" else "libero")
                or (dataset == "robotwin_clean" and r["variant"] != "clean50")
                or r["split"] != "train" or r["gap_frames"] != 1 or r["temporal_resampling"]):
            raise ValueError(f"Invalid plan row in {path}")
        cameras = episodes[(r["variant"], r["episode_id"])]
        if r["camera"] in cameras:
            raise ValueError(f"Repeated camera in {r['episode_id']}")
        cameras[r["camera"]] = r
    if len(episodes) != {"libero": 1693, "robotwin_clean": 2500}[dataset]:
        raise ValueError(f"Incomplete episode list in {path}")
    for cameras in episodes.values():
        if set(cameras) != set(CAMS[dataset]) or len({r["length"] for r in cameras.values()}) != 1:
            raise ValueError("Views missing or lengths differ")
    return episodes


def window_indices(start, length, dataset):
    last = length - 1
    if dataset == "libero":
        # LIBERO repeats its last sampled frame. RoboTwin pads the raw clip before sampling.
        last = start + (last - start) // 4 * 4
    return [min(start + offset, last) for offset in range(0, 33, 4)]


class VideoInputs:
    def __init__(self, dataset):
        if dataset != "robotwin_clean":
            raise ValueError(dataset)
        self.dataset = dataset

    def sources(self, key, rows):
        return [rows[c]["path"] for c in CAMS[self.dataset][:3]]

    def canvases(self, key, rows):
        import numpy as np
        from PIL import Image
        from readers import frames
        from openwam.dataloader.transforms.multiview import assemble_multiview_layout
        views = CAMS[self.dataset][:3]
        streams = (tuple(Image.fromarray(frame) for frame in group)
                   for group in zip(*(frames(rows[c]) for c in views), strict=True))
        canvases = [np.asarray(assemble_multiview_layout(dict(zip(views, group)), views, 384, 320))
                    for group in streams]
        if len(canvases) != rows[views[0]]["length"]:
            raise ValueError(f"Incomplete video decode for {key}")
        return canvases


def stamp(path):
    s = Path(path).stat()
    return [str(path), s.st_size, s.st_mtime_ns]


