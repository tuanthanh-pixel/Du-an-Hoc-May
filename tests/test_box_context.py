import json
import unittest

import numpy as np
import pandas as pd

from src.risk import box_context
from src.risk.evaluate_context import check_reference, evaluate


class ContextTests(unittest.TestCase):
    def test_competition_is_directional_and_excludes_self_and_other_classes(self):
        geo = np.zeros((3, 6))
        x = box_context.spatial_context([.1, .5, .8], [1, 1, 0], geo)
        np.testing.assert_allclose(x[:, 5], [1, 0, 0])
        np.testing.assert_allclose(x[:, 0], np.log1p([50, 10, 0]))
        np.testing.assert_allclose(x[:, 1], np.log1p([80, 80, 50]))
        single = box_context.spatial_context([.8], [1], geo[:1])
        self.assertFalse(single.any())

    def test_image_boundaries_and_row_order(self):
        im = np.array([2, 0, 2])
        c = np.array([.6, .8, .02])
        k = np.array([0, 0, 0])
        u = np.full(3, .3)
        g = np.zeros((3, 6))
        x, boxes = box_context.inputs(im, c, k, g, u, 3)
        np.testing.assert_allclose(x[:, 0], [.8, 0, .6])
        np.testing.assert_allclose(boxes[:, 9], np.log1p([2, 0, 60]))
        p = np.array([2, 1, 0])
        xp, bp = box_context.inputs(im[p], c[p], k[p], g[p], u[p], 3)
        np.testing.assert_allclose(xp, x)
        np.testing.assert_allclose(bp, boxes[p])
        with self.assertRaises(ValueError):
            box_context.inputs(im, c * .1, k, g, u, 3)

    def test_reference_rejects_changed_folds_or_detections(self):
        d = np.array([[0, 1, .5, .2, 1.]])
        ref = pd.DataFrame(dict(image=["a"], cls=[1], tp=[True], fold=[1],
                                one_minus_confidence=[.5], u=[.2]))
        check_reference(ref, d, ["a"], np.array([1]))
        with self.assertRaises(ValueError):
            check_reference(ref, d, ["a"], np.array([0]))
        d[0, 2] = .6
        with self.assertRaises(ValueError):
            check_reference(ref, d, ["a"], np.array([1]))

    def test_demo_and_held_boxes_match_without_label_leakage(self):
        n = 50
        cats = np.tile(["background", "smoke"], n//2)
        fold = np.arange(n) % 5
        d = np.zeros((2*n, 11))
        d[:, 0] = np.repeat(np.arange(n), 2)
        d[:, 2] = np.tile([.5, .05], n)
        d[:, 3] = .3
        d[2::4, 4] = 1
        ref = pd.DataFrame(dict(image=d[:, 0], fold=np.repeat(fold, 2), cls=0, tp=d[:, 4],
                                one_minus_confidence=1-d[:, 2], neck=.5))
        x, bx = box_context.inputs(d[:, 0].astype(int), d[:, 2], d[:, 1], d[:, 5:], d[:, 3], n)
        report, rows, demo = evaluate(d, cats, np.arange(n), fold, ref, 10, x)
        self.assertEqual(report["conditional"]["all"]["pairs"], 125)
        risk = box_context.predict_one(json.loads(json.dumps(demo)), d[:2, 2], d[:2, 1],
                                       d[:2, 5:], d[:2, 3])
        np.testing.assert_allclose(risk, rows.joint_u[:2])
        altered = d[:, 4].astype(bool) ^ (np.repeat(fold, 2) == 0)
        alt = box_context.fit(d[:, 0].astype(int), x, np.column_stack((bx, np.log(d[:, 3]))),
                              (cats != "background") ^ (fold == 0), altered, fold != 0, "joint_u")
        self.assertEqual(alt["coef"], demo["coef"])
        self.assertEqual(alt["image"], demo["image"])


if __name__ == "__main__":
    unittest.main()
