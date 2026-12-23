import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from src import ensemble_transfer as transfer


class TransferTests(unittest.TestCase):
    def test_install_only_expected_inputs_without_overwriting(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            weight = root / "runs/baseline/best.pt"
            with ZipFile(root / "E8b_inputs.zip", "w") as archive:
                archive.writestr("yolo11n.pt", b"pretrained")
                archive.writestr("runs/baseline/best.pt", b"seed3407")
                archive.writestr("reports/eda/train_phash.json", "{}")
                archive.writestr("unexpected.txt", "ignore")
            with patch.multiple(transfer, ROOT=root, checkpoint=lambda seed: weight):
                transfer.install_inputs()
                transfer.install_inputs()
                self.assertFalse((root / "unexpected.txt").exists())
                weight.write_bytes(b"different")
                with self.assertRaises(FileExistsError):
                    transfer.install_inputs()
                self.assertEqual(weight.read_bytes(), b"different")

    def test_return_zip_has_only_results_and_best_checkpoints(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / "runs/e8b"
            report = root / "reports/e8b/validation"
            report.mkdir(parents=True)
            for name in transfer.FILES:
                (report / name).write_text("example", encoding="utf-8")

            def weight(seed):
                return run / f"seed{seed}/weights/best.pt"

            for seed in transfer.SEEDS:
                directory = weight(seed).parents[1]
                (directory / "weights").mkdir(parents=True)
                for name in (*transfer.ARTIFACTS, "weights/last.pt"):
                    (directory / name).write_text(str(seed), encoding="utf-8")
            hashes = [transfer.sha256(weight(s)) for s in transfer.SEEDS]
            (report / "metrics.json").write_text(json.dumps({"checkpoint_sha256": hashes}), encoding="utf-8")
            with patch.multiple(transfer, ROOT=root, RUN=run, REPORT=report, checkpoint=weight):
                transfer.package_results()
                with ZipFile(run / "E8b_results.zip") as archive:
                    self.assertEqual(len(archive.namelist()), 13)
                    self.assertIn("reports/e8b/validation/metrics.json", archive.namelist())
                    self.assertIn("runs/e8b/seed1/weights/best.pt", archive.namelist())
                    self.assertFalse(any("last.pt" in f or "seed3407" in f for f in archive.namelist()))
                weight(1).write_text("changed", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "hashes"):
                    transfer.package_results()


if __name__ == "__main__":
    unittest.main()
