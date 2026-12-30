"""CPU checks for source identity and frame sharing in the split audit."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from openlam.evaluation.larybench.split_audit import clip_key, vlabench


class SplitAudit(unittest.TestCase):
    def test_source_and_direction(self):
        seeds = [("/unzipped/part2/task/209.mp4", "0.2 - 1.0\\n0.2 - 1.0")]
        row = {"video_path": "EgoDex/209/0_0.mp4", "dataset": "EgoDex",
               "sample_indices": "2,5,7,9,12,14,16,18,21"}
        key = clip_key(row, seeds)
        self.assertEqual(key[:4], ("part2/task/209.mp4", 0.2, 0.8, False))
        self.assertEqual(key, clip_key(dict(row, video_path="EgoDex/209/0_1.mp4"), seeds))
        self.assertNotEqual(key, clip_key(dict(row, video_path="EgoDex/209/0_1_rev.mp4"), seeds))
        self.assertNotEqual(key, clip_key(dict(row, sample_indices="1,5,7,9,12,14,16,18,21"), seeds))
        with self.assertRaises(ValueError):
            clip_key(dict(row, sample_indices="2,5"), seeds)

    def test_shared_endpoints_are_not_pairs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for split, rows in (
                ("train", [("a", "b"), ("c", "d")]),
                ("val", [("b", "c"), ("d", "e"), ("f", "g"), ("b", "a"), ("a", "b")]),
            ):
                with (root / f"vlabench_metadata_{split}.csv").open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["src_img", "tgt_img"])
                    writer.writerows(rows)
            counts = vlabench(root, root)
            self.assertEqual(counts["validation"], 5)
            self.assertEqual(counts["any_frame"], 4)
            self.assertEqual(counts["both_frames"], 3)
            self.assertEqual(counts["ordered_pair"], 1)
            self.assertEqual(counts["reversed_pair"], 1)
            self.assertEqual(counts["no_shared_frame"], 1)
            rows = (root / "vlabench_no_shared_frame.csv").read_text().splitlines()
            self.assertEqual(rows, ["val_record", "3"])


if __name__ == "__main__":
    unittest.main()
