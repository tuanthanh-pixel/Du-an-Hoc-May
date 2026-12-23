import unittest
from unittest.mock import patch

import numpy as np

from src.ensemble import fuse, labeled_rows, load_member
from src.evaluate_ensemble import evaluate, features, paired_results
from src.evaluate_risk import group_weights
from src.report_ensemble import markdown


def member(conf, x=0, cls=0):
    return np.array([[x, 0, x + 10, 10, conf, cls, 1, 2]], dtype=float)


class FusionTests(unittest.TestCase):
    def test_reject_wrong_seed(self):
        from types import SimpleNamespace
        model = SimpleNamespace(names={0: "smoke", 1: "fire"}, model=[type("Detect", (), {})()])
        with patch("torch.load", return_value={"model": model, "train_args": {"seed": 3407}}):
            with self.assertRaisesRegex(ValueError, "seed 0"):
                load_member("duplicate.pt", 0, "cpu")

    def test_one_vote_per_model_and_per_class(self):
        first = np.vstack((member(.9), member(.7)))
        votes = fuse([first, member(.8), member(.6, cls=1)])
        self.assertEqual(len(votes), 3)
        np.testing.assert_allclose(votes[:, 4], [1.7/3, .7/3, .6/3])
        np.testing.assert_allclose(votes[:, 8], [.05, 0, 0])
        np.testing.assert_allclose(votes[:, 10], [1/3, 2/3, 2/3])
        self.assertEqual(votes[2, 5], 1)

    def test_localization_and_low_score_peer(self):
        merged = fuse([member(.6), member(.3, 2), member(.003)])
        self.assertEqual(len(merged), 1)
        self.assertAlmostEqual(merged[0, 0], .6/.903)
        self.assertAlmostEqual(merged[0, 9], 2/9)
        self.assertEqual(merged[0, 10], 0)

    def test_empty_and_single(self):
        empty = np.empty((0, 8))
        votes = fuse([empty, empty, empty])
        self.assertEqual(votes.shape, (0, 11))
        rows = labeled_rows(0, votes, (10, 10, 0, 0), np.empty((0, 5)))
        self.assertEqual(rows.shape, (0, 13))
        np.testing.assert_allclose(fuse([member(.75)])[0, :8], member(.75)[0])
        with self.assertRaises(ValueError):
            fuse([empty, empty])

    def test_tp_is_recomputed_after_merging(self):
        m = np.vstack((member(.9), member(.8), member(.02, x=20)))
        votes = fuse([m, member(.9), member(.9)])
        rows = labeled_rows(0, votes, (10, 10, 0, 0), np.array([[0, .5, .5, 1, 1]]))
        np.testing.assert_array_equal(rows[:, 3], [1, 0])
        self.assertEqual(rows.shape, (2, 13))


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.fold = np.repeat(np.arange(5), 8)
        self.groups = np.arange(len(self.fold))
        self.cats = np.tile(["smoke", "fire", "background", "background"] * 2, 5)
        self.w = group_weights(self.fold, self.groups, 12, 1)
        data = []
        for i, cat in enumerate(self.cats):
            if i % 8 == 7:
                continue
            for j in range(2):
                tp = cat != "background" and j == 0
                data.append([i, i%2, .65 - j*.25, tp, .5, .5, -1, -1, 1, 2,
                             .02 if tp else .1, .1, j/3])
        self.data = np.array(data)

    def run_eval(self, single=False):
        return evaluate(self.data, self.cats, self.groups, self.fold, self.w, single)

    def test_group_overlap_rejected(self):
        self.groups[-1] = self.groups[0]
        with self.assertRaisesRegex(ValueError, "pHash"):
            self.run_eval()

    def test_disagreement_does_not_change_control_features(self):
        a = features(self.data, len(self.cats))
        self.data[:, 10:] = 0
        b = features(self.data, len(self.cats))
        for idx in [0, 1, 4]:
            np.testing.assert_array_equal(a[idx], b[idx])
        self.assertTrue(np.any(a[2] != b[2]))
        self.assertTrue(np.any(a[3] != b[3]))

    def test_no_gain_from_constant_disagreement(self):
        self.data[:, 10:] = 0
        report, _, scores, boxes = self.run_eval()
        self.assertEqual(report["conditional"]["all"]["u_only"]["estimate"], .5)
        np.testing.assert_array_equal(boxes["E"], boxes["D"])
        np.testing.assert_array_equal(scores["D_alert"], scores["E_alert"])
        np.testing.assert_array_equal(scores["B_alert"], scores["C_alert"])

    def test_five_policies_and_held_out_labels(self):
        base, counts, _, _ = self.run_eval(True)
        ens, more, scores, boxes = self.run_eval()
        self.assertEqual(set(ens["policies"]), set("BCDE"))
        self.assertIn("C_minus_B", ens["conditional"]["all"])
        pairs = paired_results({**counts, **more}, self.w, self.cats != "background")
        self.assertIn("E_vs_D", pairs)
        report = markdown(dict(A=base, ensemble=ens, paired=pairs, bootstrap=12,
                               images=40, groups=40, timing=dict(device="cpu", peak_allocated_mib=None, fps={})))
        self.assertIn("C_vs_B", report)
        self.assertEqual(ens["policies"]["E"]["no_candidate"], 5)
        # Change an outcome in fold zero. Its own fitted scores must not change.
        self.data[0, 3] = 0
        _, _, changed, rows = self.run_eval()
        for key in "BCDE":
            held = self.fold == 0
            np.testing.assert_allclose(scores[key+"_score"][held], changed[key+"_score"][held])
            np.testing.assert_allclose(boxes[key][boxes.fold == 0], rows[key][rows.fold == 0])


if __name__ == "__main__":
    unittest.main()
