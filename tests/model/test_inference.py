"""Test shared preprocessing and postprocessing with synthetic inputs."""
import unittest

import numpy as np
import torch

from src.inference import filter_detections, iou_matrix, letterbox


class InferenceTests(unittest.TestCase):
    def test_letterbox_preserves_channels_and_pads_short_side(self):
        image = np.full((2, 4, 3), [10, 20, 30], dtype=np.uint8)
        padded, scale, left, top = letterbox(image, 8)
        self.assertEqual((scale, left, top), (2, 0, 2))
        np.testing.assert_array_equal(padded[2, 0], [10, 20, 30])
        self.assertTrue(np.all(padded[:2] == 114))
        self.assertTrue(np.all(padded[6:] == 114))

    def test_nms_preserves_evidence_and_anchor_index(self):
        predictions = torch.tensor([
            [20, 20, 8, 8, .40, .05, .8, .6, .3, .2],
            [20, 20, 8, 8, .90, .05, .1, .2, .9, .8],
        ]).T.unsqueeze(0)
        boxes, indices = filter_detections(predictions, nc=2)
        self.assertEqual(indices[0].flatten().tolist(), [1])
        torch.testing.assert_close(boxes[0][0, 6:], torch.tensor([.1, .2, .9, .8]))

    def test_iou_is_pairwise(self):
        boxes = np.array([[0, 0, 2, 2], [1, 1, 3, 3]])
        np.testing.assert_allclose(iou_matrix(boxes, boxes), [[1, 1 / 7], [1 / 7, 1]])
