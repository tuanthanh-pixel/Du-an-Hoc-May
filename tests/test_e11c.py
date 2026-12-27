"""E11c contract tests without checkpoint, ONNX Runtime or image data."""
import unittest
from copy import deepcopy

import numpy as np

from src.deployment.export_onnx import CATEGORIES, CHANNELS, COUNT, DEMOS, SEED, select_images
from src.deployment.verify_onnx import compare, summarize, validate_manifest


class TestBetaExport(unittest.TestCase):
    def setUp(self):
        self.dense = np.zeros((1, 10, 8400), dtype=np.float32)
        self.result = {"decision": "alert", "alert_without_visible_box": False,
                       "background_risk": .2, "boxes": [{"class": "fire", "confidence": .75,
                       "beta_u": .03, "fp_risk": .15, "xyxy": [1., 2., 10., 12.]}]}

    def test_small_fp32_error_is_accepted(self):
        other = deepcopy(self.result)
        other["boxes"][0]["xyxy"][2] += .001
        row = compare(self.dense, self.dense + 1e-6, self.result, other)
        self.assertFalse(row["issues"])
        self.assertAlmostEqual(row["errors"]["xyxy"], .001)

    def test_all_beta_channels_are_checked_even_without_candidates(self):
        empty = {"decision": "no_candidate", "alert_without_visible_box": False,
                 "background_risk": None, "boxes": []}
        changed = self.dense.copy()
        changed[0, 7, 8123] = .1
        changed[0, 8, 13] = .9
        row = compare(self.dense, changed, empty, empty)
        self.assertEqual(set(row["issues"]), {"dense_u", "dense_p"})
        stats = summarize([{"pt": empty, "onnx": empty, **row}])
        self.assertEqual(stats["decision_matches"], 1)
        self.assertEqual(stats["passed"], 0)
        self.assertIsNone(stats["max_errors"]["fp_risk"])

    def test_alert_flip_and_missing_boxes_override_small_error(self):
        other = dict(self.result, decision="review", boxes=[])
        row = compare(self.dense, self.dense, self.result, other)
        self.assertIn("decision", row["issues"])
        self.assertIn("box_count", row["issues"])

    def test_joint_risk_and_uncertainty_are_compared(self):
        other = deepcopy(self.result)
        other["boxes"][0].update(fp_risk=.7, beta_u=.9)
        row = compare(self.dense, self.dense, self.result, other)
        self.assertEqual(set(row["issues"]), {"fp_risk", "beta_u"})

    def test_invalid_dense_output_rejected(self):
        for bad in (self.dense[:, :6], self.dense.astype(np.float16), self.dense + np.nan):
            with self.assertRaises(ValueError):
                compare(self.dense, bad, self.result, self.result)

    def test_validation_selection_balanced_deterministic_disjoint(self):
        rows = [{"image": name, "group": name, "category": "both", "e8_score": 1.}
                for name in DEMOS]
        for category in CATEGORIES:
            rows.extend({"image": f"{category}{i}.jpg", "group": f"{category}{i//2}",
                         "category": category, "e8_score": i/100} for i in range(100))
        chosen = select_images(rows, .695)
        self.assertEqual(chosen, select_images(rows, .695))
        self.assertEqual(len(chosen), 4 * COUNT)
        self.assertEqual(sum(row["reason"] == "boundary" for row in chosen), 32)
        manifest = {"seed": SEED, "opset": 17, "channels": CHANNELS, "split": "val", "images": chosen}
        validate_manifest(manifest)
        chosen[0]["group"] = chosen[1]["group"]
        with self.assertRaises(ValueError):
            validate_manifest(manifest)
        with self.assertRaises(ValueError):
            select_images(rows[:8], .695)
