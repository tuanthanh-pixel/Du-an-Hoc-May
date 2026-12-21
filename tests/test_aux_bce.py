"""Kiểm tra mô hình đối chứng E1c (src/aux_bce.py): chỉ khác E1 ở loss nhánh phụ."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs" / ".ultralytics"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.aux_bce import AuxBCEDetect, AuxBCEDetectionLoss, AuxBCEDetectionModel, aux_logit  # noqa: E402
from src.edl_beta import BetaEDLDetectionLoss, BetaEDLDetectionModel  # noqa: E402


class AuxMathTest(unittest.TestCase):
    def test_logit_is_difference(self):
        logits = torch.tensor([[1.0, 2.0, 0.5, -1.0]])  # nc = 2: [l+ smoke, l+ fire, l- smoke, l- fire]
        self.assertTrue(torch.allclose(aux_logit(logits, 2), torch.tensor([[0.5, 3.0]])))

    def test_per_element_is_plain_bce(self):
        loss = AuxBCEDetectionLoss.__new__(AuxBCEDetectionLoss)
        loss.nc = 2
        logits, target = torch.randn(3, 5, 4), (torch.rand(3, 5, 2) > 0.5).float()
        expected = F.binary_cross_entropy_with_logits(logits[..., :2] - logits[..., 2:], target, reduction="none")
        self.assertTrue(torch.allclose(loss.aux_per_element(logits, target), expected))


@unittest.skipUnless(os.environ.get("RUN_EDL_INTEGRATION") == "1", "đặt RUN_EDL_INTEGRATION=1 để chạy")
class AuxModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = AuxBCEDetectionModel("yolo11n.yaml", nc=2, verbose=False)

    def test_same_structure_as_e1(self):
        torch.manual_seed(0)
        beta = BetaEDLDetectionModel("yolo11n.yaml", nc=2, verbose=False)
        self.assertIsInstance(self.model.model[-1], AuxBCEDetect)
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), sum(p.numel() for p in beta.parameters()))
        for a, b in zip(self.model.state_dict().values(), beta.state_dict().values()):
            self.assertTrue(torch.equal(a, b))  # cùng seed -> cùng khởi tạo, kể cả cv4
        self.assertEqual(self.model.edl_config["kl_weight"], 0.0)

    def test_inference_layout(self):
        self.model.eval()
        with torch.no_grad():
            y, preds = self.model(torch.zeros(1, 3, 64, 64))
        self.assertEqual(y.shape[1], 4 + 2 + 2 + 2)
        p = y[:, 8:10]
        d = aux_logit(preds["evidence"], 2, dim=1)
        self.assertTrue(torch.allclose(p, d.sigmoid(), atol=1e-6))
        self.assertTrue(torch.allclose(y[:, 6:8], 4 * p * (1 - p), atol=1e-6))

    def test_loss_differs_only_in_aux_branch(self):
        self.model.train()
        args = type("A", (), {"box": 7.5, "cls": 0.5, "dfl": 1.5})()
        self.model.args = args
        batch = {"batch_idx": torch.zeros(1), "cls": torch.zeros(1, 1), "bboxes": torch.tensor([[0.5, 0.5, 0.3, 0.3]]),
                 "img": torch.rand(1, 3, 64, 64)}
        self.model.zero_grad()
        loss, items = self.model.loss(batch)
        loss.sum().backward()
        self.assertIsInstance(self.model.criterion, AuxBCEDetectionLoss)
        self.assertTrue(torch.isfinite(loss).all())
        self.assertIsNotNone(self.model.model[-1].cv4[0][-1].weight.grad)

        beta = BetaEDLDetectionModel("yolo11n.yaml", nc=2, verbose=False)
        beta.load_state_dict(self.model.state_dict())
        beta.train()
        beta.args = args
        _, beta_items = beta.loss(batch)
        self.assertIsInstance(beta.criterion, BetaEDLDetectionLoss)
        for k in ("box_loss", "cls_loss", "dfl_loss"):
            self.assertTrue(torch.allclose(items[k], beta_items[k]), k)
        self.assertFalse(torch.allclose(items["evidence_loss"], beta_items["evidence_loss"]))

    def test_reload_keeps_class_and_branch(self):
        head = self.model.model[-1]
        with torch.no_grad():
            for p in head.cv4.parameters():
                p.fill_(0.321)
        fresh = AuxBCEDetectionModel("yolo11n.yaml", nc=2, verbose=False)
        fresh.load({"model": self.model}, verbose=False)
        self.assertIsInstance(fresh.model[-1], AuxBCEDetect)
        for a, b in zip(fresh.model[-1].cv4.parameters(), head.cv4.parameters()):
            self.assertTrue(torch.equal(a, b))


if __name__ == "__main__":
    unittest.main()
