import unittest

from src.reporting import generate_report as report
from src.runtime import load_config


class ReportTests(unittest.TestCase):
    def test_demo_matches_frozen_results(self):
        self.assertEqual(load_config("e7b")["method"], "joint_u")
        self.assertEqual(load_config("e8")["method"], "context_u")
        rows = report.alerts()
        test = {r["model"]: r for r in rows if r["split"] == "test"}
        self.assertEqual(set(test), set(report.POLICIES.values()))
        e8 = test[report.POLICIES["e8"]]
        self.assertEqual((e8["hits"], e8["false_alarms"]), (1220, 15))
        self.assertEqual((e8["positives"], e8["negatives"]), (1272, 691))
        self.assertTrue(all((r["positives"], r["negatives"]) == (1942, 1332)
                            for r in rows if r["split"] == "validation"))

    def test_reject_modified_threshold(self):
        result = report.read_json("e8/test.json")
        result["models"]["e8"]["threshold"] += 0.000001
        with self.assertRaisesRegex(ValueError, "threshold changed"):
            report.check_test(report.read_csv("e8/test.csv"), result,
                              report.read_csv("e8/clean.csv"), report.read_json("e8/locked.json"))

    def test_paired_delta_uses_unrounded_scores(self):
        rows = {r["score"]: r for r in report.box_scores() if r["group"] == "conf_ge_0.25"}
        delta = rows["joint_u_minus_joint"]
        self.assertAlmostEqual(delta["estimate"], rows["joint_u"]["estimate"] - rows["joint"]["estimate"])
        self.assertLess(delta["low"], 0)
        self.assertGreater(delta["high"], 0)

    def test_validation_epochs(self):
        self.assertEqual([row["epoch"] for row in report.detectors()], [76, 81, 76])
