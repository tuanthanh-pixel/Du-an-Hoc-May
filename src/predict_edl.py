"""Run YOLO11 + EDL inference and save detections with class uncertainty."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs" / ".ultralytics"))

from src.edl_model import EDLYOLO  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", required=True, help="Image, video, folder, or camera index.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default=None)
    parser.add_argument("--project", default="runs/predict_edl")
    parser.add_argument("--name", default="predict")
    parser.add_argument("--save-images", action="store_true")
    args = parser.parse_args()

    weights = Path(args.weights).expanduser()
    if not weights.is_absolute():
        weights = (Path.cwd() / weights).resolve()
    if not weights.is_file():
        parser.error(f"Checkpoint not found: {weights}")

    model = EDLYOLO(str(weights))
    results = model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        project=str((ROOT / args.project).resolve()),
        name=args.name,
        save=args.save_images,
        verbose=True,
    )
    output_dir = Path(results[0].save_dir or ROOT / args.project / args.name).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for result in results:
        detections = []
        boxes = result.boxes
        if boxes is not None:
            for index, box in enumerate(boxes):
                class_id = int(box.cls.item())
                uncertainty = getattr(result, "uncertainty", None)
                class_probability = getattr(result, "class_probability", None)
                detections.append(
                    {
                        "class_id": class_id,
                        "class_name": result.names[class_id],
                        "belief_mass_confidence": float(box.conf.item()),
                        "class_probability": (
                            float(class_probability[index].item()) if class_probability is not None else None
                        ),
                        "vacuity_uncertainty": (
                            float(uncertainty[index].item()) if uncertainty is not None else None
                        ),
                        "xyxy": [float(value) for value in box.xyxy[0].tolist()],
                    }
                )
        records.append({"source": result.path, "detections": detections})

    report_path = output_dir / "edl_predictions.json"
    report_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"EDL predictions saved to: {report_path}")


if __name__ == "__main__":
    main()
