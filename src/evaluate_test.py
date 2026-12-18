"""Evaluate a trained detector on the held-out test split.

Run from the repository root, for example:
    python src/evaluate_test.py --weights runs/baseline/yolo11n/weights/best.pt --device 0

This script only evaluates. It does not train, tune thresholds, or change weights.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs" / ".ultralytics"))


def resolve_path(value: str, *, base: Path = ROOT) -> Path:
    """Resolve CLI paths relative to the current directory, then the project."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    current_relative = (Path.cwd() / path).resolve()
    if current_relative.exists():
        return current_relative
    return (base / path).resolve()


def metric_report(metrics: Any, names: dict[int, str] | list[str]) -> dict[str, Any]:
    """Convert Ultralytics detection metrics to JSON-friendly values."""
    box = metrics.box
    class_ids = [int(class_id) for class_id in box.ap_class_index]
    class_names = names if isinstance(names, dict) else dict(enumerate(names))

    per_class = []
    for row, class_id in enumerate(class_ids):
        precision, recall, ap50, ap = box.class_result(row)
        per_class.append(
            {
                "class_id": class_id,
                "class_name": str(class_names.get(class_id, class_id)),
                "precision": float(precision),
                "recall": float(recall),
                "mAP50": float(ap50),
                "mAP50_95": float(ap),
                "images": int(metrics.nt_per_image[class_id]),
                "instances": int(metrics.nt_per_class[class_id]),
            }
        )

    return {
        "precision": float(box.mp),
        "recall": float(box.mr),
        "mAP50": float(box.map50),
        "mAP50_95": float(box.map),
        "per_class": per_class,
        "speed_ms_per_image": {
            key: float(value) for key, value in metrics.speed.items()
        },
        "uncertainty_metrics": getattr(metrics, "edl_summary", None),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights",
        required=True,
        help="Path to a trained checkpoint, usually best.pt.",
    )
    parser.add_argument(
        "--data",
        default="data.yaml",
        help="Dataset YAML (default: data.yaml in the project root).",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument(
        "--device",
        default=None,
        help="Ultralytics device, e.g. 0 or cpu; defaults to automatic selection.",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--project", default="runs/test_evaluation")
    parser.add_argument("--name", default="test")
    args = parser.parse_args()

    weights = resolve_path(args.weights)
    data_yaml = resolve_path(args.data)
    project = resolve_path(args.project)
    if not weights.is_file():
        parser.error(f"Checkpoint not found: {weights}")
    if not data_yaml.is_file():
        parser.error(f"Dataset YAML not found: {data_yaml}")

    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "test" not in data:
        parser.error(f"Dataset YAML must define a test split: {data_yaml}")

    dataset_root = Path(data.get("path") or data_yaml.parent)
    if not dataset_root.is_absolute():
        dataset_root = (data_yaml.parent / dataset_root).resolve()
    data["path"] = str(dataset_root)

    try:
        from ultralytics import __version__ as ultralytics_version
        sys.path.insert(0, str(ROOT))
        from src.edl_beta import BetaEDLYOLO, is_beta_checkpoint
        from src.edl_model import EDLYOLO
    except ImportError as exc:
        raise SystemExit(
            "Ultralytics is not installed in this environment. Install project dependencies first."
        ) from exc

    # Ultralytics 8.4.239 accepts a YAML path here, not a dict.
    project.mkdir(parents=True, exist_ok=True)
    resolved_yaml = project / f"{args.name}_data.yaml"
    resolved_yaml.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")

    started_utc = datetime.now(timezone.utc).isoformat()
    model = (BetaEDLYOLO if is_beta_checkpoint(weights) else EDLYOLO)(str(weights))
    result = model.val(
        data=str(resolved_yaml),
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(project),
        name=args.name,
        exist_ok=False,
        plots=True,
        verbose=True,
    )

    save_dir = Path(result.save_dir).resolve()
    report = {
        "started_utc": started_utc,
        "split": "test",
        "weights": str(weights),
        "data_yaml": str(data_yaml),
        "dataset_root": str(dataset_root),
        "ultralytics_version": ultralytics_version,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "device": str(args.device if args.device is not None else "auto"),
        "imgsz": args.imgsz,
        "batch": args.batch,
        "metrics": metric_report(result, model.names),
        "save_dir": str(save_dir),
    }
    report_path = save_dir / "test_metrics.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Test report saved to: {report_path}")


if __name__ == "__main__":
    main()
