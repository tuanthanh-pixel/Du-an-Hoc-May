"""Chẩn đoán run EDL trên tập VALIDATION (không đụng test), không train lại.

    python src/diagnose_edl.py [--weights runs/proposed/yolo11n_edl-2/weights/best.pt]

Đánh giá cùng một checkpoint với hai cách tính điểm phát hiện:
  belief  : belief mass e_k / S (cách hiện tại)
  sigmoid : sigmoid(logit_k), giống baseline YOLO
Nếu "sigmoid" cao hơn rõ rệt thì phần mAP bị mất là do hàm điểm, không phải do mô hình.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs" / ".ultralytics"))

import torch  # noqa: E402

import src.edl_model as E  # noqa: E402


def sigmoid_inference(self, x):
    boxes = self._get_decode_boxes(x)
    logits = x["scores"].transpose(1, 2)
    _, mean_probability, vacuity = E.evidence_to_dirichlet(logits)
    scores = torch.cat((logits.float().sigmoid(), vacuity, mean_probability), dim=-1).transpose(1, 2)
    return torch.cat((boxes, scores), dim=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="runs/proposed/yolo11n_edl-2/weights/best.pt")
    ap.add_argument("--data", default="data.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    original = E.EDLDetect._inference
    out = {}
    for name, fn in (("belief", original), ("sigmoid", sigmoid_inference)):
        E.EDLDetect._inference = fn
        r = E.EDLYOLO(args.weights).val(data=args.data, split="val", imgsz=args.imgsz, batch=16, device=args.device,
                                          workers=2, plots=False, verbose=False, project=str(ROOT / "runs" / "diagnose"),
                                          name=name, exist_ok=True)
        out[name] = {"mAP50": float(r.box.map50), "mAP50_95": float(r.box.map), "precision": float(r.box.mp),
                     "recall": float(r.box.mr), "per_class_mAP50_95": [float(v) for v in r.box.maps]}
    E.EDLDetect._inference = original
    path = ROOT / "runs" / "diagnose" / "score_function.json"
    path.write_text(json.dumps({"weights": args.weights, "split": "val", **out}, indent=2), encoding="utf-8")
    print("\nKET QUA (validation)")
    for k, v in out.items():
        print(f"{k:8s} mAP@50 {v['mAP50']:.4f}  mAP@50:95 {v['mAP50_95']:.4f}  P {v['precision']:.3f}  R {v['recall']:.3f}")
    print(f"Da luu: {path}")


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    main()
