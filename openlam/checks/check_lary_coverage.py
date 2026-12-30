"""CPU contract checks for the native epoch-20 classification summary."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from openlam.evaluation.larybench.probes import read_native_scores


class ClassificationCoverage(unittest.TestCase):
    def score(self, dataset: str, classes: int, rows: int) -> dict:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "classification" / dataset / "example"
            folder.mkdir(parents=True)
            log = "epoch,val_acc\n" + "".join(
                f"{epoch},{75 if epoch == 1 else 50}\n" for epoch in range(1, 21)
            )
            (folder / "log_r0.csv").write_text(log, encoding="utf-8")
            counts = [[0] * classes for _ in range(classes)]
            counts[0][0] = rows // 2
            counts[0][1] = rows - counts[0][0]
            (folder / "confusion_matrix.json").write_text(
                json.dumps({"confusion_matrix": counts}), encoding="utf-8"
            )
            return read_native_scores(root, "example", dataset, [])

    def test_indexed_and_scored_counts(self):
        for dataset, classes, indexed, scored in (
            ("human_1st", 123, 195690, 194560),
            ("robot_1st", 54, 161527, 159744),
        ):
            with self.subTest(dataset=dataset):
                result = self.score(dataset, classes, scored)
                self.assertEqual(result["indexed_validation_rows"], indexed)
                self.assertEqual(result["validation_rows"], scored)
                self.assertEqual(result["unscored_validation_rows"], indexed - scored)
                self.assertEqual(result["native_confusion_matrix_rows"], scored)
                self.assertEqual(result["top1_percent"], 50)
                self.assertEqual(result["best_epoch_top1_percent"], 75)
                self.assertEqual(result["epoch"], 20)

    def test_inconsistent_coverage(self):
        for rows in (195690, 195696, 194559, 194561):
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, "coverage"):
                self.score("human_1st", 123, rows)


if __name__ == "__main__":
    unittest.main()
