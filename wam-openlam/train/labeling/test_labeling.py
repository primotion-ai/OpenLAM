"""CPU-only regression tests for alignment, packing, publication and verification."""
import json
import os
import shutil
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import cache, compare, extract, plan
from .inputs import COUNTS, FPS, N_SHARDS, VIEWS, digest, identity, key, pairs, publish, read, source_stat


class TinyTeacher:
    """Use frame values as identifiable outputs so an episode/view swap fails."""
    device = torch.device("cpu")
    weights = Path("fixture")
    identity = {"sha256": "fixture", "step": 50000}

    def __init__(self, args):
        pass

    def __call__(self, x):
        values = x[:, 0, 0, 0, 0]*1000 + x[:, 1, 0, 0, 0]
        return values[:, None, None].expand(-1, 7, 1024).numpy().copy()


class LabelTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_video_offset_and_tail(self):
        import av
        path = self.root/"shared.mkv"
        with av.open(str(path), "w") as container:
            stream = container.add_stream("ffv1", rate=10)
            stream.width = stream.height = 32
            stream.pix_fmt = "bgr0"
            for i in range(8):
                frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), 10*i, np.uint8), format="rgb24")
                frame.pts = i
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        row = dict(source_stat=source_stat(path), format="video", length=5, start_seconds=.2, fps=10)
        chunks = list(pairs(path, row, 3))
        self.assertEqual([i for i, _ in chunks], [0, 3])
        actual = torch.cat([x for _, x in chunks])[:, :, 0, 0, 0]
        np.testing.assert_allclose(actual*255, [[20, 30], [30, 40], [40, 50], [50, 60]], atol=1e-4)
        with self.assertRaises(ValueError):
            list(pairs(path, dict(row, length=7)))

    def test_legacy_and_marked_jpeg(self):
        import cv2
        import h5py
        from robotwin.code.benchmarks.robotwin.video_cache.official_image_codec import encode_image_bit
        path = self.root/"frames.hdf5"
        frame = np.full((32, 32, 3), [240, 10, 5], np.uint8)
        with h5py.File(path, "w") as f:
            f["images"] = np.array([cv2.imencode(".jpg", frame)[1].tobytes(), encode_image_bit(frame)])
        row = dict(source_stat=source_stat(path), format="hdf5_jpeg", image_key="images", length=2)
        _, x = list(pairs(path, row))[0]
        self.assertTrue(torch.all(x[0, :, 0] > .9) and torch.all(x[0, :, 2] < .1))

    def test_shuffled_chunks(self):
        row = dict(variant="a", episode_id=0, camera="cam", length=6)
        x = torch.arange(10, dtype=torch.float32).reshape(5, 2, 1, 1, 1)
        with self.assertRaisesRegex(ValueError, "Discontinuous"):
            extract.scatter(extract.pack([(row, 1, x)], 2), TinyTeacher(None), None)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            extract.scatter(extract.pack([(row, 0, x[:4])], 3), TinyTeacher(None), None)

    def test_full_cycle(self):
        for bench in VIEWS:
            with self.subTest(bench=bench), patch.dict(COUNTS, {bench: (3, 9)}), \
                    patch.dict(N_SHARDS, {bench: 2}), patch.object(extract, "Teacher", TinyTeacher), \
                    patch.dict(os.environ, {"RANK": "0", "WORLD_SIZE": "1"}):
                self.exercise(bench)

    def exercise(self, bench):
        root = self.root/bench
        args = SimpleNamespace(bench=bench, raw=root, repair_video=None, batch_size=3, workers=2,
                               labels=root/"labels", plan=root/"plan.jsonl", alignment=root/"align.json", stats=None)
        rows, expected = [], {}
        alignment = {}
        for i, n in enumerate((3, 5, 4)):
            ep = f"task/episode_{i}" if bench == "robotwin" else i
            alignment[str(i)] = dict(variant="set", episode_id=ep, length=n)
            for j, name in enumerate(VIEWS[bench]):
                if bench == "robotwin":
                    path = root/"task/aloha_agilex/data"/f"episode_{i}.hdf5"
                elif bench == "libero":
                    path = root/"set/videos/chunk-000"/name/f"{i}.mp4"
                else:
                    path = root/"videos"/name/"chunk-000"/f"{i}.mp4"
                if not path.exists():
                    publish(path, b"test")
                row = dict(**alignment[str(i)], suite=bench, camera=name, split="train",
                           task="task", fps=FPS[bench], gap_frames=1, temporal_resampling=False,
                           path=str(path), image_key=f"vision/{name}/colors", source_stat=source_stat(path))
                rows.append(row)
                x = torch.arange(n*2, dtype=torch.float32).reshape(n, 2, 1, 1, 1) + 10*i + 100*j
                expected[key(row)] = x[:n-1]
        publish(args.alignment, alignment)
        publish(args.plan, b"".join((json.dumps(r)+"\n").encode() for r in rows))
        episodes = plan.groups(rows, bench, args.alignment)
        with self.assertRaises(ValueError):
            plan.groups(rows[:-1], bench, args.alignment)
        with self.assertRaises(ValueError):
            plan.groups(rows+[rows[0]], bench, args.alignment)

        def decode(path, row, chunk):
            self.assertEqual(path, Path(row["path"]))
            for offset in range(0, row["length"]-1, 2):
                yield offset, expected[key(row)][offset:offset+2]

        with patch.object(extract, "pairs", decode):
            extract.extract(args, rows)
        self.assertFalse((args.labels/"_SUCCESS.json").exists())
        with patch.object(extract, "pairs", side_effect=AssertionError("Already complete")):
            extract.extract(args, rows)
        signature = identity(read(args.labels/"contract_rank_0.json"))
        for row in rows:
            np.testing.assert_array_equal(cache.load(args.labels, row, signature), TinyTeacher(None)(expected[key(row)]))
        cache.finalize(args, episodes, verify=False)
        cache.finalize(args, episodes, verify=True)
        stats = read(args.labels/"la_stats.json")
        self.assertEqual(stats["cameras"], list(VIEWS[bench][:3]))
        self.assertEqual(stats["transitions"], [9]*len(stats["cameras"]))
        for j, cam in enumerate(stats["cameras"]):
            true = np.concatenate([TinyTeacher(None)(expected[key(r)]) for r in rows if r["camera"] == cam])
            self.assertAlmostEqual(stats["camera_mean"][j], true.mean(dtype=np.float64))
        self.assertEqual(read(args.labels/"contract_rank_1.json")["plan_sha256"], digest(args.plan))
        with self.assertRaises(ValueError):
            extract.extract(args, rows)
        args.reference = root/"reference"
        args.reference_plan = None
        args.max_abs = 0
        shutil.copytree(args.labels, args.reference)
        compare.compare(args, rows, episodes, probe=False)
        path, _ = cache.paths(args.labels, rows[0])
        path.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "Checksum"):
            cache.finalize(args, episodes, verify=True)


if __name__ == "__main__":
    unittest.main()
