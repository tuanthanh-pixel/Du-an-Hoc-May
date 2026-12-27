"""Consistency checks for the recorded first YOLO11n baseline run."""

import csv
import hashlib
import json
import unittest

from src.paths import BASELINE_WEIGHTS, ROOT

REPORT_DIR = ROOT / "reports/model/baseline"


class BaselineTrainingReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (REPORT_DIR / "experiment_metadata.json").open(encoding="utf-8") as f:
            cls.metadata = json.load(f)
        with (REPORT_DIR / "results.csv").open(encoding="utf-8", newline="") as f:
            cls.rows = list(csv.DictReader(f))

    def test_best_epoch_and_validation_metrics_match_csv(self):
        best_epoch = self.metadata["best_epoch"]
        row = next(r for r in self.rows if int(r["epoch"]) == best_epoch)
        metric_columns = {
            "precision(B)": "metrics/precision(B)",
            "recall(B)": "metrics/recall(B)",
            "mAP50(B)": "metrics/mAP50(B)",
            "mAP50-95(B)": "metrics/mAP50-95(B)",
        }

        for metadata_key, csv_key in metric_columns.items():
            with self.subTest(metric=metadata_key):
                self.assertAlmostEqual(
                    self.metadata["best_epoch_validation"][metadata_key],
                    float(row[csv_key]),
                    places=5,
                )

    def test_recorded_run_has_expected_completion(self):
        self.assertEqual(self.metadata["epochs_completed"], len(self.rows))
        self.assertEqual(self.metadata["epochs_completed"], 86)
        self.assertEqual(self.metadata["best_epoch"], 76)
        self.assertEqual(self.metadata["stopped_by"], "EarlyStopping (patience=10)")

    @unittest.skipUnless(BASELINE_WEIGHTS.is_file(), "Requires the local baseline checkpoint")
    def test_local_checkpoint_matches_locked_baseline(self):
        lock = json.loads((ROOT / "reports/e8/locked.json").read_text(encoding="utf-8"))
        self.assertEqual(hashlib.sha256(BASELINE_WEIGHTS.read_bytes()).hexdigest(), lock["checkpoints"]["baseline"])

    def test_run_is_baseline_validation_not_official_test(self):
        self.assertEqual(
            self.metadata["architecture"],
            "YOLO11n standard baseline (no uncertainty head)",
        )
        self.assertFalse(self.metadata["official_test_evaluated"])

    def test_separate_test_evaluation_report_is_present_and_sane(self):
        with (REPORT_DIR / "test_metrics.json").open(encoding="utf-8") as f:
            report = json.load(f)

        self.assertEqual(report["split"], "test")
        self.assertEqual(report["images"], 4306)
        self.assertEqual(report["instances"], 5189)
        for metric, value in report["metrics"].items():
            with self.subTest(metric=metric):
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)


if __name__ == "__main__":
    unittest.main()
