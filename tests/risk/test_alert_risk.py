import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data_tools import split_validation
from src.risk.alert_risk import decide, fit_model, image_features, score
from src.risk.evaluate_risk import (aggregate, evaluate, group_weights, metrics, partitions,
                               split_folds, thresholds)


class ValidationHashTests(unittest.TestCase):
    def test_cached_hashes_need_no_opencv_and_follow_input_order(self):
        with TemporaryDirectory() as folder:
            cache = Path(folder) / "hashes.json"
            cache.write_text('{"a.jpg": "a1", "b.jpg": "b2"}', encoding="utf-8")
            with patch.object(split_validation, "CACHE", cache), patch.dict("sys.modules", {"cv2": None}):
                values = split_validation.load_hashes([Path("b.jpg"), Path("a.jpg")])
            self.assertEqual(values, [0xB2, 0xA1])

    def test_missing_contrib_points_to_separate_environment(self):
        with patch.dict("sys.modules", {"cv2": object()}):
            with self.assertRaisesRegex(RuntimeError, "requirements/phash.txt"):
                split_validation.image_phash(Path("image.jpg"))


class AlertRiskTests(unittest.TestCase):
    def test_context_and_uncertainty_follow_top_box(self):
        x = image_features([.2, .8, .4, .001], [1, 1, 0, 1], [.3, .1, .4, .6])
        np.testing.assert_allclose(x, [.8, np.log(4), 1, np.log(4), np.log(21),
                                      np.log(41), np.log(4), np.log(.1)])
        with self.assertRaises(ValueError):
            image_features([.1], [2], [.3])

    def test_no_candidate_and_separate_display(self):
        model = {"method": "confidence", "features": [], "candidate": .01,
                 "thresholds": {"0.9": .1}}
        self.assertEqual(decide(model, [], [], [], .9)["decision"], "no_candidate")
        self.assertEqual(decide(model, [.08], [1], [.4], .9)["decision"], "review")
        result = decide(model, [.2], [1], [.2], .9)
        self.assertEqual(result["decision"], "alert")
        self.assertEqual(result["display_indices"], [])
        self.assertEqual(decide(model, [.3, .02], [0, 1], [.1, .1], .9)["display_indices"], [0])

    def test_outcomes_do_not_enter_features(self):
        d = pd.DataFrame({"image": [r"C:\val\a.jpg", "/val/a.jpg"], "class_id": [0, 1],
                          "confidence": [.7, .2], "u": [.1, .4], "result": ["FP", "TP"]})
        names = ["a.jpg", "missing.jpg"]
        x, out = aggregate(d, names)
        np.testing.assert_allclose(out, [[.2, .2, 0, 1, 0, 2], [0]*6])
        d["result"] = "FP"
        np.testing.assert_array_equal(x, aggregate(d, names)[0])
        with self.assertRaises(ValueError):
            aggregate(d, ["unexpected.jpg"])

    def test_threshold_counts_misses_and_ties(self):
        s = np.array([.9, .4, .4, 0, .99])
        pos = np.array([True, True, True, True, False])
        hit = pos & (s > 0)
        weights = np.array([[1]*5, [4, 0, 0, 0, 1], [1, 1, 1, 3, 1]])
        np.testing.assert_array_equal(thresholds(s, hit, pos, weights, .75), [.4, .9, np.inf])

    def test_bootstrap_and_folds_preserve_groups(self):
        groups = np.repeat(np.arange(40), 2)
        cats = np.tile(["smoke", "background"], 40)
        fold = split_folds(cats, groups)
        weights = group_weights(fold, groups, 25, 3407)
        np.testing.assert_array_equal(weights[:, ::2], weights[:, 1::2])
        for j in range(5):
            a, b, c = partitions(fold, j)
            self.assertTrue(np.all(a.astype(int) + b + c == 1))
            for part in (a, b, c):
                self.assertFalse(set(groups[part]) & set(groups[~part]))

    def test_recall_does_not_credit_wrong_or_reviewed_boxes(self):
        out = np.array([[.4, .4, 0, 1, 1, 1], [.02, 0, .02, 1, 0, 2], [0]*6, [0]*6])
        cats = np.array(["fire", "smoke", "smoke", "background"])
        m = metrics(np.array([False, True, True, True]), cats != "background", cats, out)
        self.assertEqual(m["recall"], 1/3)
        self.assertEqual(m["image_recall"], 2/3)
        self.assertEqual(m["visible_recall"], 0)
        self.assertEqual(m["fpr"], 1)

    def test_held_predictions_and_thresholds_ignore_held_outcomes(self):
        groups = np.arange(100)
        cats = np.tile(["background", "fire", "smoke", "both"], 25)
        pos = cats != "background"
        x = np.stack([image_features([.7 if p else .2], [0], [.2]) for p in pos])
        out = np.zeros((100, 6))
        out[pos, 0] = .7
        out[:, 5] = 1
        results, rows, demo = evaluate(x, out, cats, groups, repeats=12)
        held = rows.fold.to_numpy() == 0
        train, _, _ = partitions(rows.fold.to_numpy(), 0)
        altered = pos ^ held
        refit = fit_model(x, altered, train, "context_u")
        self.assertEqual(refit["coef"], demo["coef"])
        np.testing.assert_allclose(score(json.loads(json.dumps(demo)), x[held]),
                                   rows.context_u[held])
        out[held, 0] = 0
        # The same evaluation fold's threshold is determined solely from its calibration folds.
        _, cal, _ = partitions(rows.fold.to_numpy(), 0)
        cut = thresholds(score(demo, x[cal]), out[cal, 0] > 0, pos[cal], np.ones((1, cal.sum())), .9)
        self.assertAlmostEqual(cut[0], demo["thresholds"]["0.9"])
        self.assertEqual(results["models"]["context_u"]["0.9"]["recall"], 1)


if __name__ == "__main__":
    unittest.main()
