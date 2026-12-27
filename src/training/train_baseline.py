"""Train the YOLO11n baseline and record its reproducibility metadata.

Run from the repository root after installing Ultralytics:
    python -m src.training.train_baseline

The script never evaluates on the official test split. Ultralytics writes
checkpoints, plots, and metrics under runs/baseline/yolo11n/.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

import torch

from src.paths import ROOT
from src.training.config import git_revision, load_config

CONFIG = ROOT / "configs" / "baseline_train.yaml"
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs" / ".ultralytics"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--device", help="Ultralytics device, e.g. 0 or cpu")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO, __version__ as ultralytics_version
    except ImportError as exc:
        raise SystemExit(
            "Ultralytics is not installed. Install it in the active environment, "
            "then rerun this script."
        ) from exc

    settings = load_config(CONFIG)
    overrides = {key: value for key, value in vars(args).items() if value is not None}
    for key, value in overrides.items():
        settings[key] = value
    model_name = settings.pop("model")

    model = YOLO(model_name)
    started_utc = datetime.now(timezone.utc).isoformat()
    result = model.train(**settings)
    save_dir = Path(result.save_dir).resolve()
    metadata = {
        "started_utc": started_utc,
        "model": model_name,
        "architecture": "YOLO11n standard baseline (no uncertainty head)",
        "ultralytics_version": ultralytics_version,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "git_revision": git_revision(),
        "settings": settings,
        "official_test_evaluated": False,
    }
    (save_dir / "experiment_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Baseline run saved to: {save_dir}")
    print(f"Metadata saved to: {save_dir / 'experiment_metadata.json'}")


if __name__ == "__main__":
    main()
