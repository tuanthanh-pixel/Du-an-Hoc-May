import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.e8d_gate import class_inputs, class_truth, held_counts, thresholds
from src.evaluate_e8d import evaluate
from src.report_e8d import save


class E8dTests(unittest.TestCase):
    def setUp(self):
        images, boxes = [], []
        for j in range(5):
            for cat in ("smoke", "fire", "both", "background", "background"):
                i = len(images)
                pos = cat != "background"
                images.append(dict(image=f"{i}.jpg", group=i, fold=j, category=cat,
                                   B_score=.8 if pos else .2, B_alert=pos,
                                   has_tp=pos, H_score=.5, H_alert=True))
                for cls in (0, 1):
                    correct = cat == "both" or cat == ("smoke", "fire")[cls]
                    boxes.append(dict(image_id=i, cls=cls, tp=correct, fold=j,
                                      confidence=.8 if correct else .2,
                                      score_std=.01, iou_spread=.1, missing=0.))
        self.images = pd.DataFrame(images)
        self.boxes = pd.DataFrame(boxes)

    def test_secondary_class_and_label_independence(self):
        top, ctx, extra = class_inputs(self.boxes, len(self.images))
        np.testing.assert_allclose(top[:2], [[.8, .2], [.2, .8]])
        self.boxes["tp"] = ~self.boxes.tp
        self.boxes["missing"] = .5
        changed = class_inputs(self.boxes, len(self.images))
        np.testing.assert_array_equal(ctx, changed[1])
        self.assertFalse(np.array_equal(extra, changed[2]))

    def test_tp_class_alignment(self):
        with self.assertRaisesRegex(ValueError, "Class hit"):
            class_truth(np.array(["smoke"]), np.array([[.8, .8, 0]]))

    def test_wrong_trigger_does_not_count_as_smoke(self):
        present = np.array([[True, False], [False, True], [False, False]])
        score = np.array([[.1, .9], [.2, .7], [.6, .8]])
        cuts = np.array([[.5, .7], [np.inf, np.inf]])
        counts, _ = held_counts(score, cuts, present, present, np.ones((2, 3)))
        np.testing.assert_array_equal(counts[0], [1, 2, 0, 0, 1, 1])
        self.assertTrue(np.isnan(counts[1]).all())

    def test_distinct_thresholds_and_infeasible_draw(self):
        present = np.array([[True, False], [False, True], [False, False]])
        q = np.array([[.2, 0], [0, .8], [.1, .3]])
        weights = np.array([[1, 1, 1], [0, 1, 1]])
        split = thresholds(q, present, present, np.arange(3), weights, True)
        joint = thresholds(q, present, present, np.arange(3), weights, False)
        np.testing.assert_array_equal(split[0], [.2, .8])
        np.testing.assert_array_equal(joint[0], [.2, .2])
        self.assertTrue(np.isinf(split[1]).all())

    def test_guard_does_not_ignore_misses(self):
        present = np.array([[True, False], [True, False], [False, True]])
        hit = present.copy()
        hit[0, 0] = False
        cuts = thresholds(np.full((3, 2), .8), present, hit, np.arange(3), np.ones((1, 3)), True)
        self.assertTrue(np.isinf(cuts).all())

    @patch("src.evaluate_e8d.probability", side_effect=AssertionError("unexpected fit"))
    def test_audit_never_fits(self, mock):
        stats, _, _ = evaluate(self.images, self.boxes, self.images, 0, audit=True)
        self.assertEqual(set(stats["policies"]), {"B", "B_split"})
        self.images.loc[0, "B_alert"] = False
        with self.assertRaisesRegex(ValueError, "reproduce B"):
            evaluate(self.images, self.boxes, self.images, 0, audit=True)

    @patch("src.evaluate_e8d.probability", side_effect=lambda x, *a: np.full(len(x), .5))
    def test_seven_policies_and_return_package(self, mock):
        stats, alerts, blocked = evaluate(self.images, self.boxes, self.images, 4)
        self.assertEqual(len(stats["policies"]), 7)
        self.assertEqual(stats["paired"]["L_vs_K"]["fpr_reduction"]["estimate"], 0.)
        with tempfile.TemporaryDirectory() as folder:
            dest = save(Path(folder), stats, alerts, blocked, False)
            with ZipFile(dest) as z:
                self.assertEqual(set(z.namelist()), {"README.md", "alerts.csv", "metrics.json", "blocked_H.csv"})
                self.assertEqual(json.loads(z.read("metrics.json"))["bootstrap"], 4)
        self.images.loc[0, "H_alert"] = False
        with self.assertRaisesRegex(ValueError, "reproduce H"):
            evaluate(self.images, self.boxes, self.images, 4)


if __name__ == "__main__":
    unittest.main()
