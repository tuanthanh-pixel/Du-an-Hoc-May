import unittest

import numpy as np
import torch

from src.risk.box_features import geometry, neck_vectors
from src.risk.evaluate_boxes import analyze, concordance, matched_pairs


class BoxRiskTests(unittest.TestCase):
    def test_anchor_offsets_do_not_mix_scales(self):
        maps = [torch.tensor([[[1., 2.]], [[3., 4.]]]), torch.tensor([[[5.]]])]
        result = neck_vectors(maps, np.array([2, 0, 1]))
        np.testing.assert_array_equal(result, [[0, 0, 5], [1, 3, 0], [2, 4, 0]])
        with self.assertRaises(ValueError):
            neck_vectors(maps, np.array([3]))

    def test_support_uses_only_overlapping_anchors_and_selected_class(self):
        dense = np.array([[5, 5, 10, 10, .5, .2], [5, 5, 10, 10, .5, .001],
                          [100, 100, 10, 10, .1, .7]])
        geo = geometry(np.array([[0, 0, 10, 10]]), np.array([1]), dense, (10, 10, 0, 0))
        np.testing.assert_allclose(geo[0], [.5, .5, 0, 0, np.log(2), np.log1p(.201)])

    def test_matching_requires_same_bin_class_and_fold(self):
        c = np.array([.255, .256, .254, .269, .258, .252])
        cls = np.array([0, 0, 1, 0, 0, 0])
        tp = np.array([False, True, True, True, True, True])
        fold = np.array([0, 0, 0, 0, 1, 0])
        i, j = matched_pairs(c, cls, tp, fold)
        np.testing.assert_array_equal(i, [0, 0])
        np.testing.assert_array_equal(j, [1, 5])
        np.testing.assert_array_equal(concordance(np.array([.3, .3, 0, 0, 0, .1]), i, j), [.5, 1])

    def test_model_learns_extra_information_when_supplied(self):
        data = np.zeros((80, 13))
        images = np.arange(len(data))
        data[:, 0] = images
        data[:, 1] = (images // 2) % 2
        data[:, 2:4] = [.4, .1]
        data[:, 4] = images % 2
        data[:, 11] = data[:, 4] * 2 - 1
        report, _, demo = analyze(data, images % 5, images, repeats=10)
        self.assertEqual(demo["held_fold"], 0)
        cond = report["conditional"]["all"]
        self.assertAlmostEqual(cond["confidence"]["estimate"], .5)
        self.assertAlmostEqual(cond["neck"]["estimate"], 1.)
        self.assertAlmostEqual(cond["neck_u_minus_neck"]["estimate"], 0.)


if __name__ == "__main__":
    unittest.main()
