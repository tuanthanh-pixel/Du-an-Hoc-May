import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parents[1]/"runs/.ultralytics"))
os.environ.setdefault("YOLO_OFFLINE", "true")

import numpy as np
import torch
from torch import nn
from ultralytics.nn.modules.head import Detect

from src.mc_dropout import insert_dropout, sample_head, switches
from src.mc_predictions import ap_rows, candidates, disagreement
from src.mc_report import decision, package


class DropoutTests(unittest.TestCase):
    @torch.inference_mode()
    def test_head_roundtrip_and_only_dropout_changes(self):
        torch.manual_seed(7)
        head = Detect(nc=2, ch=(8, 16, 32)).eval()
        head.stride = torch.tensor([8., 16., 32.])
        features = [torch.randn(1, c, s, s) for c, s in ((8, 8), (16, 4), (32, 2))]
        before = head(features)[0].clone()
        state = head.state_dict()
        insert_dropout(head)
        head.eval()
        head.load_state_dict(state, strict=True)
        torch.testing.assert_close(before, head(features)[0])
        with self.assertRaises(ValueError):
            insert_dropout(head)
        buffer = io.BytesIO()
        torch.save(head, buffer)
        buffer.seek(0)
        restored = torch.load(buffer, map_location="cpu", weights_only=False)
        self.assertEqual(len(switches(restored)), 6)
        running = [m.running_mean.clone() for m in restored.modules() if isinstance(m, nn.BatchNorm2d)]
        draws = sample_head(restored, features, samples=6, chunk=3)
        self.assertEqual(tuple(draws.shape), (6, 6, 84))
        self.assertFalse(torch.equal(draws[0, :4], draws[1, :4]))
        self.assertFalse(torch.equal(draws[0, 4:], draws[1, 4:]))
        self.assertFalse(any(m.training for m in restored.modules()))
        after = [m.running_mean for m in restored.modules() if isinstance(m, nn.BatchNorm2d)]
        for a, b in zip(running, after):
            torch.testing.assert_close(a, b)
        torch.testing.assert_close(before, restored(features)[0])
        with self.assertRaises(ValueError):
            sample_head(restored.train(), features)

    def test_preserve_anchor_identity_and_uncertainty(self):
        draws = torch.zeros((2, 6, 9))
        draws[:, :, 6] = torch.tensor([[10, 10, 10, 10, .8, .05], [12, 10, 10, 10, .4, .5]])
        draws[:, :, 2] = torch.tensor([[40, 40, 10, 10, .1, .9], [40, 40, 10, 10, .1, .9]])
        boxes, det = candidates(draws, (64, 64, 0, 0))
        self.assertEqual(len(boxes), 2)
        np.testing.assert_allclose(boxes[:, 4], [.9, .6])
        np.testing.assert_allclose(boxes[:, 8], [0., .2], atol=1e-7)
        np.testing.assert_allclose(boxes[:, 10], [0., .5])
        self.assertGreater(boxes[1, 9], 0)
        gt = np.array([[1, 40/64, 40/64, 10/64, 10/64]])
        tp = ap_rows(det, gt, (64, 64, 0, 0))[0]
        self.assertTrue(tp[0].all())
        self.assertFalse(tp[1].any())

    def test_empty_and_deterministic(self):
        boxes, det = candidates(torch.zeros(5, 6, 9), (64, 64, 0, 0))
        self.assertEqual(boxes.shape, (0, 11))
        self.assertEqual(ap_rows(det, np.empty((0, 5)), (64, 64, 0, 0))[0].shape, (0, 10))
        np.testing.assert_array_equal(disagreement(np.ones((1, 2, 6)), np.array([0, 1])), np.zeros((2, 3)))

    def test_strict_improvement_or_stop(self):
        def status(hits, false, feasible=True):
            policy = dict(recall=hits/1942, false_alarms=false, folds=[dict(calibration_feasible=feasible)])
            return decision(policy, 1942, 1332)["status"]
        self.assertEqual(status(1762, 31), "STOP")
        self.assertEqual(status(1761, 20), "STOP")
        self.assertEqual(status(1800, 32), "STOP")
        self.assertEqual(status(1800, 30, False), "STOP")
        self.assertEqual(status(1763, 31), "CONTINUE")
        self.assertEqual(status(1762, 30), "CONTINUE")

    def test_only_primary_policy_drives_decision_and_return_zip(self):
        policy = dict(recall=1762/1942, false_alarms=31, smoke_only=.85, visible_recall=.86,
                      fpr=31/1332, folds=[dict(calibration_feasible=True)])
        model = dict(policies={"E": policy}, conditional={"all": {"E": {"estimate": .6}}},
                     paired={}, fps=10., map50=.7, map50_95=.4)
        report = dict(decision=decision(policy, 1942, 1332), models={"mc10": model})
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "train").mkdir()
            for name in ("alerts.csv", "off_boxes.csv", "mc10_boxes.csv", "train/args.yaml",
                         "train/results.csv", "best.pt", "last.pt"):
                (out / name).write_bytes(b"fixture")
            with ZipFile(package(out, out / "best.pt", report)) as z:
                self.assertEqual(len(z.namelist()), 8)
                self.assertNotIn("last.pt", z.namelist())
                self.assertEqual(z.read("weights/best.pt"), b"fixture")
                self.assertEqual(json.loads(z.read("metrics.json"))["decision"]["status"], "STOP")


if __name__ == "__main__":
    unittest.main()
