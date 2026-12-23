import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.e8c_data import SIGNALS, review, validate
from src.evaluate_e8c import evaluate, inputs, save


class E8cTests(unittest.TestCase):
    def setUp(self):
        rows, boxes = [], []
        for fold in range(5):
            for j in range(8):
                i = len(rows)
                cls = j % 2
                positive = j < 4
                c = .25 if j % 4 >= 2 else .10
                rows.append(dict(image=f"{i}.jpg", fold=fold, group=i, category=(
                    ("smoke", "fire")[cls] if positive else "background"),
                    B_score=c, D_score=.5, E_score=.5, D_alert=False, E_alert=False))
                boxes.append(dict(image_id=i, fold=fold, cls=cls, confidence=c, tp=positive,
                                  score_std=.1, iou_spread=.2, missing=1/3))
        self.images, self.boxes = pd.DataFrame(rows), pd.DataFrame(boxes)

    def test_class_and_display_boundary(self):
        _, image, box = inputs(self.boxes, len(self.images))
        for designs in (image, box):
            slots = designs["H"][:, -12:].reshape(-1, 4, 3)
            np.testing.assert_array_equal(slots[:4].sum(2).argmax(1), [0, 2, 1, 3])
            np.testing.assert_allclose(slots.sum(1), designs["G"][:, -3:])

    def test_features_ignore_outcomes_and_saved_predictions(self):
        a = inputs(self.boxes, 40)
        self.boxes["tp"] = ~self.boxes.tp
        self.boxes["E"] = 123.
        b = inputs(self.boxes, 40)
        for left, right in zip(a[1:], b[1:]):
            for key in left:
                np.testing.assert_array_equal(left[key], right[key])
        self.boxes[SIGNALS] = 0.
        _, image, box = inputs(self.boxes, 40)
        np.testing.assert_array_equal(a[1]["F"], image["F"])
        np.testing.assert_array_equal(a[2]["F"], box["F"])

    def test_reject_leakage_and_alignment_errors(self):
        validate(self.images, self.boxes)
        self.images.loc[39, "group"] = 0
        with self.assertRaisesRegex(ValueError, "pHash"):
            validate(self.images, self.boxes)
        self.images.loc[39, "group"] = 39
        self.boxes.loc[0, "fold"] = 1
        with self.assertRaisesRegex(ValueError, "misaligned"):
            validate(self.images, self.boxes)

    def test_review_does_not_reclassify_or_read_labels(self):
        self.images.loc[0, "D_alert"] = True
        scores = {"a": np.arange(40), "b": -np.arange(40)}
        _, masks = review(self.images, self.boxes, scores)
        self.boxes["tp"] = False
        _, changed = review(self.images, self.boxes, scores)
        for key, mask in masks.items():
            self.assertEqual(mask.sum(), 5)
            self.assertFalse(mask[0])
            np.testing.assert_array_equal(mask, changed[key])
        self.assertEqual(self.images.D_alert.sum(), 1)

    @patch("src.evaluate_e8c.probability", side_effect=lambda x, *a, **kw: np.full(len(x), .5))
    def test_control_mismatch_and_result_package(self, mock):
        with self.assertRaisesRegex(ValueError, "not reproduced"):
            evaluate(self.images, self.boxes, 4)
        self.images[["D_alert", "E_alert"]] = True
        result, alerts, boxes = evaluate(self.images, self.boxes, 4)
        self.assertEqual(result["conditional"]["all"]["H_minus_F"]["estimate"], 0)
        self.assertEqual(result["paired"]["H_vs_F"]["fpr_reduction"]["estimate"], 0)
        with tempfile.TemporaryDirectory() as folder:
            path = save(Path(folder), result, alerts, boxes)
            with ZipFile(path) as archive:
                self.assertEqual(set(archive.namelist()), {"README.md", "metrics.json", "alerts.csv", "boxes.csv"})
                self.assertEqual(json.loads(archive.read("metrics.json"))["images"], 40)


if __name__ == "__main__":
    unittest.main()
