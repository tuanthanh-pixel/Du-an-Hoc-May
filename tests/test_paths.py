import json
import unittest
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

from src.paths import baseline_checkpoint, beta_checkpoint


class LegacyCommandsTest(unittest.TestCase):
    def test_old_commands_forward_to_current_main(self):
        commands = {
            "alert_risk": "risk.alert_risk",
            "evaluate_risk": "risk.evaluate_risk",
            "analyze_uncertainty": "evaluation.analyze_uncertainty",
            "evaluate_test": "evaluation.evaluate_test",
            "run_edl": "training.run_edl",
            "run_training": "training.run_baseline",
            "train_baseline": "training.train_baseline",
            "train_edl": "training.train_edl",
            "setup_telegram": "deployment.setup_telegram",
            "run_e9": "deployment.local_server",
            "run_e10": "video.benchmark",
            "run_e11a": "video.compare_policies",
            "e11c_export": "deployment.export_onnx",
            "run_e11c": "deployment.verify_onnx",
            "run_e11d": "deployment.build_site",
            "run_e13": "reporting.system_metrics",
            "run_e15": "reporting.generate_report",
        }
        for old, current in commands.items():
            with self.subTest(command=old):
                self.assertIs(import_module(f"src.{old}").main, import_module(f"src.{current}").main)


class CheckpointPathsTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.runs = Path(tmp.name) / "runs"
        self.runs.mkdir()

    def test_recorded_baseline_takes_priority_over_new_run(self):
        new = self.runs / "baseline/yolo11n/weights/best.pt"
        new.parent.mkdir(parents=True)
        new.touch()
        self.assertEqual(baseline_checkpoint(self.runs), new)
        recorded = self.runs / "baseline/baseline_yolo11n_ket_qua/best.pt"
        recorded.parent.mkdir()
        recorded.touch()
        self.assertEqual(baseline_checkpoint(self.runs), recorded)

    def test_beta_without_state_or_after_moving_a_project(self):
        recorded = self.runs / "proposed/yolo11n_edl_beta/weights/best.pt"
        recorded.parent.mkdir(parents=True)
        recorded.touch()
        self.assertEqual(beta_checkpoint(self.runs), recorded)
        state = self.runs / "training_state_edl_beta.json"
        state.write_text(json.dumps({"status": "hoàn thành", "run": "runs/old"}), encoding="utf-8")
        self.assertEqual(beta_checkpoint(self.runs), recorded)

    def test_only_finished_beta_run_overrides_analysis_default(self):
        latest = self.runs / "new/weights/best.pt"
        latest.parent.mkdir(parents=True)
        latest.touch()
        state = self.runs / "training_state_edl_beta.json"
        for status in ("đang chạy", "hoàn thành"):
            state.write_text(json.dumps({"status": status, "run": "runs/new"}), encoding="utf-8")
            self.assertEqual(beta_checkpoint(self.runs) == latest, status == "hoàn thành")
