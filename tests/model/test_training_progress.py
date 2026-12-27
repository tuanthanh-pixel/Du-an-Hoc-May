"""Exercise training bookkeeping with temporary state and no model training."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from src.paths import ROOT
from src.training import progress, run_baseline, run_edl
from src.training.config import load_config


class TrainingProgressTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        self.state = self.run / run_edl.STATE.name

    def test_config_paths_resolve_from_repository(self):
        for config, project in (("baseline_train", "baseline"), ("edl_beta_train", "proposed")):
            settings = load_config(ROOT / "configs" / f"{config}.yaml")
            self.assertEqual(Path(settings["data"]), ROOT / "data.yaml")
            self.assertEqual(Path(settings["project"]), ROOT / "runs" / project)

    def test_interrupted_and_resumed_runs_keep_separate_state(self):
        baseline = self.run / run_baseline.STATE.name
        report = Mock()
        progress.save_state(baseline, status="đang chạy")
        with progress.track_training(self.state, report):
            progress.save_state(self.state, run=str(self.run), pid=42)
            raise KeyboardInterrupt
        paused = progress.load_state(self.state)
        self.assertEqual(paused["status"], "tạm dừng")
        self.assertIsNone(paused["pid"])
        with progress.track_training(self.state, report):
            self.assertEqual(progress.load_state(self.state)["run"], str(self.run))
        self.assertEqual(progress.load_state(self.state)["status"], "hoàn thành")
        self.assertEqual(progress.load_state(baseline)["status"], "đang chạy")
        self.assertEqual(report.call_count, 2)

    def test_failure_is_recorded_and_propagated(self):
        report = Mock()
        with self.assertRaisesRegex(RuntimeError, "failed"):
            with progress.track_training(self.state, report):
                raise RuntimeError("failed")
        self.assertEqual(progress.load_state(self.state)["status"], "lỗi")
        report.assert_called_once_with()

    def test_restore_backup_after_partial_write(self):
        last = self.run / "weights" / "last.pt"
        last.parent.mkdir()
        last.write_bytes(b"complete")
        progress.backup_checkpoint(last)
        last.write_bytes(b"partial")
        with patch.object(progress, "usable", side_effect=[None, True]):
            self.assertEqual(progress.resumable(str(self.run)), last)
        self.assertEqual(last.read_bytes(), b"complete")
        self.assertEqual(last.with_name("last_hong.pt").read_bytes(), b"partial")

    def test_completed_epochs_block_restart_when_weights_are_missing(self):
        (self.run / "results.csv").write_text(
            f"epoch,{progress.M95}\n1,0.1\n1,0.2\n2,\n", encoding="utf-8"
        )
        self.assertEqual(progress.read_rows(str(self.run)), [{"epoch": "1", progress.M95: "0.2"}])
        with self.assertRaises(SystemExit):
            progress.resumable(str(self.run))

    def test_test_split_requires_completed_training_and_validation(self):
        with (
            patch.object(run_edl, "STATE", self.state),
            patch.object(run_edl, "ROOT", self.run),
            patch.object(run_edl, "cuda", return_value=False),
            patch("src.evaluation.evaluate_test.main") as evaluate,
        ):
            progress.save_state(self.state, status="tạm dừng", run=str(self.run))
            with self.assertRaises(SystemExit):
                run_edl.run_test()
            progress.save_state(self.state, status="hoàn thành")
            with self.assertRaises(SystemExit):
                run_edl.run_test()
            evaluate.assert_not_called()
            (self.run / "results.csv").write_text(
                f"epoch,{progress.M50},{progress.M95}\n1,0.65,0.4\n", encoding="utf-8"
            )
            run_edl.run_test()
            evaluate.assert_called_once()
            self.assertIn(str(self.run / "weights" / "best.pt"), evaluate.call_args.args[0])
