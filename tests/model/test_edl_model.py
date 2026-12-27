"""Small mathematical checks for the EDL components; no dataset/model run."""

import unittest
import os

import torch

from src.edl_model import (
    EDLDetectionModel,
    _uncertainty_auroc,
    dirichlet_kl_to_uniform,
    evidential_mse_loss,
    evidence_to_dirichlet,
)

from ultralytics.cfg import get_cfg
from ultralytics.utils import nms


class EvidentialMathTests(unittest.TestCase):
    def test_dirichlet_mean_and_vacuity_are_valid(self):
        logits = torch.tensor([[0.0, 1.0], [-2.0, 0.5]])
        evidence, mean, vacuity = evidence_to_dirichlet(logits)

        self.assertTrue(torch.all(evidence >= 0))
        torch.testing.assert_close(mean.sum(dim=-1), torch.ones(2))
        self.assertTrue(torch.all((vacuity > 0) & (vacuity <= 1)))

    def test_uniform_dirichlet_has_zero_kl_to_uniform(self):
        alpha = torch.ones((3, 2), dtype=torch.float32)
        torch.testing.assert_close(dirichlet_kl_to_uniform(alpha), torch.zeros(3), atol=1e-6, rtol=0)

    def test_evidential_loss_is_finite_and_backpropagates(self):
        logits = torch.tensor([[0.2, -0.4], [-1.0, 1.2]], requires_grad=True)
        loss = evidential_mse_loss(logits, torch.tensor([0, 1]), kl_weight=0.5).mean()

        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_empty_positive_batch_returns_differentiable_zero(self):
        logits = torch.empty((0, 2), requires_grad=True)
        loss = evidential_mse_loss(logits, torch.empty((0,), dtype=torch.long)).sum()

        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        self.assertEqual(tuple(logits.grad.shape), (0, 2))

    def test_vacuity_ranks_errors_above_correct_detections(self):
        auc = _uncertainty_auroc(
            torch.tensor([0.1, 0.2, 0.8, 0.9]).numpy(),
            torch.tensor([False, False, True, True]).numpy(),
        )
        self.assertEqual(auc, 1.0)


@unittest.skipUnless(
    os.environ.get("RUN_EDL_INTEGRATION") == "1",
    "Set RUN_EDL_INTEGRATION=1 on the training machine to run model smoke checks.",
)
class EDLModelIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cls.model = EDLDetectionModel("yolo11n.yaml", nc=2, verbose=False).to(cls.device)
        cls.model.args = get_cfg()

    def _batch(self, positive=True):
        image = torch.rand((2, 3, 64, 64), device=self.device)
        if positive:
            batch_idx = torch.tensor([0], device=self.device)
            classes = torch.tensor([[0.0]], device=self.device)
            boxes = torch.tensor([[0.5, 0.5, 0.25, 0.25]], device=self.device)
        else:
            batch_idx = torch.empty((0,), dtype=torch.long, device=self.device)
            classes = torch.empty((0, 1), device=self.device)
            boxes = torch.empty((0, 4), device=self.device)
        return image, {"img": image, "batch_idx": batch_idx, "cls": classes, "bboxes": boxes}

    def test_forward_and_nms_preserve_uncertainty_extras(self):
        self.model.eval()
        image, _ = self._batch()
        with torch.no_grad():
            output = self.model(image)
        prediction = output[0]
        self.assertEqual(prediction.shape[1], 4 + 2 + 1 + 2)
        detections = nms.non_max_suppression(prediction, conf_thres=0.0, nc=2)
        self.assertTrue(all(det.shape[1] == 9 for det in detections))

    def test_loss_backward_with_and_without_positive_assignments(self):
        self.model.train()
        for positive in (True, False):
            image, batch = self._batch(positive)
            self.model.zero_grad(set_to_none=True)
            prediction = self.model(image)
            loss, items = self.model.loss(batch, prediction)
            self.assertTrue(torch.isfinite(loss))
            self.assertIn("edl_cls_loss", items)
            loss.backward()
            self.assertTrue(any(p.grad is not None for p in self.model.parameters()))


if __name__ == "__main__":
    unittest.main()
