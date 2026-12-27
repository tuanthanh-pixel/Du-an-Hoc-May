import json
import unittest

import numpy as np
import pandas as pd

from src.risk.alert_data import sha256
from src.risk.alert_risk import ROOT, decide, image_features
from src.risk.calibrate_alerts import POLICIES, calibrate, cross_validate, freeze, quantiles, train_policy
from src.data_tools.clean_manifest import independent_groups
from src.risk.final_alerts import evaluate_locked
from src.risk.report_alerts import breakdown


class CalibrationTests(unittest.TestCase):
    def test_reject_group_overlap_before_fitting(self):
        pos = np.array([True, False])
        data = {"beta": (np.empty((2, 8)), np.zeros((2, 6)))}
        with self.assertRaisesRegex(ValueError, "disjoint"):
            train_policy(data, pos, np.array([5, 5]), pos, ~pos, "e8", np.ones((1, 2)))

    def test_transitive_exclusion(self):
        known = {"train.jpg": "0"}
        test = {"direct.jpg": "ff", "bridge.jpg": "ffff", "clean.jpg": "ffffffffffffffff"}
        clean = independent_groups(known, test)
        self.assertEqual(list(clean.image), ["clean.jpg"])

    def test_weighted_quantile_counts_misses_and_ties(self):
        q = np.array([.7, .4, .4, 0., .99])
        hit = np.array([True, True, True, False, False])
        pos = np.array([True, True, True, True, False])
        w = np.array([[1, 1, 1, 1, 1], [1, .5, .25, .25, 1], [0, 0, 0, 0, 1]])
        np.testing.assert_array_equal(quantiles(q, hit, pos, w, .75), [.4, .4, np.inf])
        np.testing.assert_array_equal(quantiles(q, hit, pos, w, .8), [np.inf, .4, np.inf])

    def test_additional_constraint_protects_small_groups(self):
        q = np.array([.8]*9 + [.3])
        groups = np.array([0]*9 + [1])
        pos = np.ones(10, dtype=bool)
        w = np.ones((1, 10))
        self.assertEqual(calibrate(q, pos, pos, groups, w, .9, False)[0], .8)
        self.assertEqual(calibrate(q, pos, pos, groups, w, .9, True)[0], .3)
        hit = pos.copy()
        hit[-1] = False
        self.assertTrue(np.isinf(calibrate(q, hit, pos, groups, w, .9, True)[0]))

    def test_policy_round_trip_and_held_out_labels(self):
        n = 100
        fold = np.arange(n) % 5
        cats = np.tile(["smoke", "background", "fire", "both"], 25)
        groups = np.arange(n)
        pos = cats != "background"
        x = np.stack([image_features([.7 if p else .1], [0], [.2]) for p in pos])
        out = np.zeros((n, 6))
        out[pos, 0] = .7
        out[pos, 3:5] = 1
        data = dict(beta=(x, out), baseline=(x, out))
        cv, predictions = cross_validate(data, cats, groups, fold, repeats=8)
        self.assertEqual(cv["models"]["e8"]["recall"], 1)
        self.assertFalse(predictions.e8_alert[~pos].any())
        locked = json.loads(json.dumps(freeze(data, cats, groups, fold)))
        final, rows = evaluate_locked(locked, data, cats, groups, repeats=8)
        self.assertEqual(final["models"]["e8"]["false_alarms"], 0)
        expected = decide(locked["models"]["e8"], [.7], [0], [.2], .9)
        self.assertEqual(expected["decision"], "alert")
        _, changed = evaluate_locked(locked, data, np.roll(cats, 1), groups, repeats=8)
        np.testing.assert_array_equal(rows.e8_alert, changed.e8_alert)
        np.testing.assert_array_equal(rows.e8_score, changed.e8_score)


class SavedE8Tests(unittest.TestCase):
    directory = ROOT / "reports/e8"

    def test_demo_matches_locked_model(self):
        locked = json.loads((self.directory / "locked.json").read_text(encoding="utf-8"))
        demo = json.loads((self.directory / "demo.json").read_text(encoding="utf-8"))
        self.assertEqual(demo, locked["models"]["e8"])
        self.assertEqual(locked["manifest_sha256"], sha256(self.directory / "clean.csv"))
        self.assertFalse(set(locked["calibration_folds"]) & set(locked["train_folds"]))

    def test_archived_predictions_match_thresholds_and_metrics(self):
        for part in ["validation", "test"]:
            with self.subTest(part=part):
                report = json.loads((self.directory / f"{part}.json").read_text(encoding="utf-8"))
                rows = pd.read_csv(self.directory / f"{part}.csv")
                self.assertTrue(rows.image.is_unique)
                if part == "test":
                    self.assertEqual(report["lock_sha256"], sha256(self.directory / "locked.json"))
                    manifest = pd.read_csv(self.directory / "clean.csv")
                    self.assertTrue(rows[["image", "group"]].equals(manifest))
                else:
                    self.assertTrue((rows.groupby("group").fold.nunique() == 1).all())
                breakdown(rows, report, "beta_best_tp" if part == "test" else "best_tp")
                negative = rows.category == "background"
                for name in POLICIES:
                    m = report["models"][name]
                    if part == "test":
                        threshold = m["threshold"]
                    else:
                        threshold = rows.fold.map({v["fold"]: v["threshold"] for v in m["folds"]})
                    flag = rows[name + "_score"] >= threshold
                    np.testing.assert_array_equal(flag, rows[name + "_alert"])
                    self.assertAlmostEqual(flag[negative].mean(), m["fpr"])


if __name__ == "__main__":
    unittest.main()
