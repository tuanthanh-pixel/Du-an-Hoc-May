"""Train the YOLO11n + EDL proposed model.

Run from the repository root:
    python src/train_edl.py --device 0                      # main model E1 (per-class Beta evidence)
    python src/train_edl.py --device 0 --variant dirichlet  # superseded Dirichlet baseline for comparison

The run uses train/validation only. It never evaluates the test split.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs" / ".ultralytics"))

from src.edl_beta import BetaEDLYOLO  # noqa: E402
from src.edl_model import EDLYOLO  # noqa: E402


CONFIGS = {"dirichlet": ROOT / "configs" / "edl_train.yaml", "beta": ROOT / "configs" / "edl_beta_train.yaml"}
MODEL_CLASSES = {"dirichlet": EDLYOLO, "beta": BetaEDLYOLO}
DESCRIPTIONS = {
    "dirichlet": ("YOLO11n with evidential class branch", "Evidential Deep Learning (Dirichlet)", "vacuity = K / sum(alpha)"),
    "beta": ("YOLO11n with a separate per-class Beta evidence branch", "Evidential Deep Learning (per-class Beta)",
             "u = 2 / (alpha + beta) of the predicted class"),
}


def git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=sorted(CONFIGS), default="beta")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--device", help="Ultralytics device, e.g. 0 or cpu")
    parser.add_argument("--kl-weight", type=float)
    parser.add_argument("--annealing-epochs", type=int)
    args = parser.parse_args()

    config = yaml.safe_load(CONFIGS[args.variant].read_text(encoding="utf-8"))
    edl_config = config.pop("edl")
    model_name = config.pop("model")
    for key in ("epochs", "imgsz", "batch", "device"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    if args.kl_weight is not None:
        edl_config["kl_weight"] = args.kl_weight
    if args.annealing_epochs is not None:
        edl_config["annealing_epochs"] = args.annealing_epochs

    config["data"] = str((ROOT / config["data"]).resolve())
    config["project"] = str((ROOT / config["project"]).resolve())

    from ultralytics import __version__ as ultralytics_version

    model = MODEL_CLASSES[args.variant](model_name, edl_config=edl_config)
    started_utc = datetime.now(timezone.utc).isoformat()
    model.train(**config)

    save_dir = Path(model.trainer.save_dir).resolve()
    metadata = {
        "started_utc": started_utc,
        "variant": args.variant,
        "architecture": DESCRIPTIONS[args.variant][0],
        "uncertainty_method": DESCRIPTIONS[args.variant][1],
        "uncertainty_score": DESCRIPTIONS[args.variant][2],
        "ultralytics_version": ultralytics_version,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "git_revision": git_revision(),
        "edl_config": edl_config,
        "settings": config,
        "test_split_evaluated": False,
        "notes": [
            "Initial research pilot; tune only on validation.",
            "YOLO11 has no separate objectness branch; quality-target BCE is applied on every anchor and the assigner uses sigmoid scores.",
            "Detection confidence for NMS is sigmoid(logit); per-class Beta u and p are retained as extras."
            if args.variant == "beta"
            else "Detection confidence for NMS is evidential belief mass; posterior class probability and vacuity are retained as extras.",
        ],
    }
    metadata_path = save_dir / "edl_experiment_metadata.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"EDL run saved to: {save_dir}")
    print(f"EDL metadata saved to: {metadata_path}")


if __name__ == "__main__":
    main()
