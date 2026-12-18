"""Kiểm tra toán học và tích hợp của nhánh evidence Beta (src/edl_beta.py)."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs" / ".ultralytics"))

import torch  # noqa: E402

from src.edl_beta import (  # noqa: E402
    BetaEDLDetect,
    BetaEDLDetectionModel,
    beta_evidential_loss,
    beta_parameters,
)


class BetaMathTest(unittest.TestCase):
    def test_parameters_split_and_minimum(self):
        logits = torch.zeros(3, 4)  # nc = 2: [e+ smoke, e+ fire, e- smoke, e- fire]
        alpha, beta = beta_parameters(logits, 2)
        self.assertEqual(alpha.shape, (3, 2))
        self.assertTrue(torch.all(alpha > 1) and torch.all(beta > 1))

    def test_uncertainty_independent_of_probability(self):
        # Cùng xác suất 0,5 nhưng tổng evidence khác nhau -> độ bất định khác nhau.
        low = beta_parameters(torch.tensor([[-5.0, -5.0]]), 1)
        high = beta_parameters(torch.tensor([[5.0, 5.0]]), 1)
        p = lambda ab: (ab[0] / (ab[0] + ab[1])).item()  # noqa: E731
        u = lambda ab: (2 / (ab[0] + ab[1])).item()  # noqa: E731
        self.assertAlmostEqual(p(low), p(high), places=6)
        self.assertGreater(u(low), 0.9)
        self.assertLess(u(high), 0.5)

    def test_loss_decreases_with_correct_evidence(self):
        target = torch.ones(1)
        weak = beta_evidential_loss(torch.tensor([1.5]), torch.tensor([1.5]), target, 1.0)
        strong = beta_evidential_loss(torch.tensor([20.0]), torch.tensor([1.0]), target, 1.0)
        wrong = beta_evidential_loss(torch.tensor([1.0]), torch.tensor([20.0]), target, 1.0)
        self.assertLess(strong.item(), weak.item())
        self.assertLess(weak.item(), wrong.item())

    def test_gradient_reaches_positive_evidence(self):
        logits = torch.tensor([[-3.0, -3.0]], requires_grad=True)
        alpha, beta = beta_parameters(logits, 1)
        beta_evidential_loss(alpha, beta, torch.ones(1, 1), 0.0).sum().backward()
        self.assertLess(logits.grad[0, 0].item(), 0)  # tăng evidence ủng hộ làm giảm loss


@unittest.skipUnless(os.environ.get("RUN_EDL_INTEGRATION") == "1", "đặt RUN_EDL_INTEGRATION=1 để chạy")
class BetaModelTest(unittest.TestCase):
    def setUp(self):
        self.model = BetaEDLDetectionModel("yolo11n.yaml", nc=2, verbose=False)

    def test_head_and_inference_shape(self):
        head = self.model.model[-1]
        self.assertIsInstance(head, BetaEDLDetect)
        self.model.eval()
        with torch.no_grad():
            y, preds = self.model(torch.zeros(1, 3, 64, 64))
        self.assertEqual(y.shape[1], 4 + 2 + 2 + 2)
        self.assertEqual(preds["evidence"].shape[1], 4)
        u = y[:, 6:8]
        self.assertTrue(torch.all((u > 0) & (u <= 1)))

    def test_loss_backward_with_and_without_positives(self):
        self.model.train()
        self.model.args = type("A", (), {"box": 7.5, "cls": 0.5, "dfl": 1.5})()
        for boxes in (torch.zeros(0, 4), torch.tensor([[0.5, 0.5, 0.3, 0.3]])):
            n = len(boxes)
            batch = {"batch_idx": torch.zeros(n), "cls": torch.zeros(n, 1), "bboxes": boxes,
                     "img": torch.rand(1, 3, 64, 64)}
            self.model.zero_grad()
            loss, items = self.model.loss(batch)
            loss.sum().backward()
            self.assertTrue(torch.isfinite(loss).all())
            grad = self.model.model[-1].cv4[0][-1].weight.grad
            self.assertIsNotNone(grad)
            self.assertTrue(torch.isfinite(grad).all())

    def test_reload_keeps_trained_evidence_branch(self):
        head = self.model.model[-1]
        with torch.no_grad():
            for p in head.cv4.parameters():
                p.fill_(0.123)
        fresh = BetaEDLDetectionModel("yolo11n.yaml", nc=2, verbose=False)
        fresh.load({"model": self.model}, verbose=False)
        for a, b in zip(fresh.model[-1].cv4.parameters(), head.cv4.parameters()):
            self.assertTrue(torch.equal(a, b))


if __name__ == "__main__":
    unittest.main()
