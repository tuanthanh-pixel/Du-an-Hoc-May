"""Consistency checks for the recorded first YOLO11n baseline run."""

import csv
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "runs" / "baseline" / "baseline_yolo11n_ket_qua"
TEST_REPORT = ROOT / "runs" / "test_evaluation" / "baseline_yolo11n_test" / "test_metrics.json"


@unittest.skipUnless(
    (RUN_DIR / "experiment_metadata.json").is_file()
    and (RUN_DIR / "results.csv").is_file()
    and (RUN_DIR / "best.pt").is_file(),
    "Local training artifacts are not present (they are not committed to Git).",
)
class BaselineTrainingReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (RUN_DIR / "experiment_metadata.json").open(encoding="utf-8") as f:
            cls.metadata = json.load(f)
        with (RUN_DIR / "results.csv").open(encoding="utf-8", newline="") as f:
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

    def test_recorded_run_has_expected_completion_and_checkpoint(self):
        self.assertEqual(self.metadata["epochs_completed"], len(self.rows))
        self.assertEqual(self.metadata["epochs_completed"], 86)
        self.assertEqual(self.metadata["best_epoch"], 76)
        self.assertEqual(self.metadata["stopped_by"], "EarlyStopping (patience=10)")
        self.assertTrue((RUN_DIR / "best.pt").is_file())

    def test_run_is_baseline_validation_not_official_test(self):
        self.assertEqual(
            self.metadata["architecture"],
            "YOLO11n standard baseline (no uncertainty head)",
        )
        self.assertFalse(self.metadata["official_test_evaluated"])

    def test_separate_test_evaluation_report_is_present_and_sane(self):
        if not TEST_REPORT.is_file():
            self.skipTest("Local test evaluation artifacts are not present.")
        with TEST_REPORT.open(encoding="utf-8") as f:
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
