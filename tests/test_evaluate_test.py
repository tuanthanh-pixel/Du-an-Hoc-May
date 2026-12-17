"""Unit tests for formatting evaluation results, without running inference."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluate_test import metric_report  # noqa: E402


class MetricReportTests(unittest.TestCase):
    def test_formats_overall_and_per_class_metrics(self):
        box = SimpleNamespace(
            ap_class_index=[0, 1],
            class_result=lambda row: [(0.81, 0.76, 0.82, 0.50), (0.74, 0.62, 0.71, 0.38)][row],
            mp=0.78,
            mr=0.69,
            map50=0.76,
            map=0.44,
        )
        metrics = SimpleNamespace(
            box=box,
            nt_per_image=[2081, 1115],
            nt_per_class=[2311, 2878],
            speed={"preprocess": 0.5, "inference": 23.4, "loss": 0.0, "postprocess": 0.4},
        )

        report = metric_report(metrics, {0: "smoke", 1: "fire"})

        self.assertEqual(report["precision"], 0.78)
        self.assertEqual(report["recall"], 0.69)
        self.assertEqual(report["mAP50"], 0.76)
        self.assertEqual(report["mAP50_95"], 0.44)
        self.assertEqual(report["per_class"][0]["class_name"], "smoke")
        self.assertEqual(report["per_class"][1]["instances"], 2878)
        self.assertEqual(report["speed_ms_per_image"]["inference"], 23.4)


if __name__ == "__main__":
    unittest.main()
