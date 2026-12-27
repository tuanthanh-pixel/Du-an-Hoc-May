"""Compare a packaged Beta ONNX model against locked E8/E7b on CPU."""
import argparse
import io
import json
import os
import platform
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from src.risk.alert_risk import load_detector, predict_frame
from src.runtime import CONFIG_HASHES, WEIGHTS_HASH, load_config
from src.deployment.export_onnx import CATEGORIES, CHANNELS, COUNT, INPUTS, MODEL, RUN, SEED, sha256

# Absolute error limits, fixed before the validation replay. Coordinates are pixels.
LIMITS = {"dense_xywh": .1, "dense_conf": 1e-4, "dense_u": 1e-4, "dense_p": 1e-4,
          "background_risk": .001, "xyxy": .5, "confidence": 1e-4, "beta_u": 1e-4, "fp_risk": .001}
SLICES = {"dense_xywh": (0, 4), "dense_conf": (4, 6), "dense_u": (6, 8), "dense_p": (8, 10)}


def compare(a, b, reference, candidate):
    """Check all dense anchors, then compare the actual E9 API fields in display order."""
    for y in (a, b):
        if y.shape != (1, 10, 8400) or y.dtype != np.float32 or not np.isfinite(y).all():
            raise ValueError("Expected finite float32 output [1,10,8400]")
    delta = np.abs(a - b)
    errors = {key: float(delta[:, i:j].max()) for key, (i, j) in SLICES.items()}
    issues = [key for key in ("decision", "alert_without_visible_box") if reference[key] != candidate[key]]
    x, y = reference["background_risk"], candidate["background_risk"]
    if (x is None) != (y is None):
        issues.append("candidate")
    elif x is not None:
        errors["background_risk"] = abs(x - y)
    left, right = reference["boxes"], candidate["boxes"]
    if len(left) != len(right):
        issues.append("box_count")
    if [box["class"] for box in left] != [box["class"] for box in right]:
        issues.append("classes")
    else:
        for first, second in zip(left, right):
            for key in ("confidence", "beta_u", "fp_risk", "xyxy"):
                diff = float(np.max(np.abs(np.asarray(first[key]) - second[key])))
                if not np.isfinite(diff):
                    raise ValueError(key)
                errors[key] = max(errors.get(key, 0.), diff)
    issues.extend(k for k, error in errors.items() if not np.isfinite(error) or error > LIMITS[k])
    return {"errors": errors, "issues": issues}


def validate_manifest(manifest):
    rows = manifest["images"]
    n = len(CATEGORIES) * COUNT
    if (manifest["split"] != "val" or manifest["seed"] != SEED or manifest["channels"] != CHANNELS
            or manifest["opset"] != 17 or len(rows) != n or len({r["image"] for r in rows}) != n
            or len({r["group"] for r in rows}) != n
            or Counter(r["category"] for r in rows) != Counter({c: COUNT for c in CATEGORIES})):
        raise ValueError("Invalid E11c validation manifest")


class Capture:
    """Feed the unmodified predict_frame path. NMS mutates xywh, so copy first."""

    def __init__(self, names, infer):
        self.names = names
        self.infer = infer

    def __call__(self, tensor):
        y = self.infer(tensor)
        self.dense = y.numpy().copy()
        return y, {}


def summarize(rows):
    return {
        "images": len(rows),
        "visible_boxes_pt": sum(len(r["pt"]["boxes"]) for r in rows),
        "visible_boxes_onnx": sum(len(r["onnx"]["boxes"]) for r in rows),
        "decisions_pt": dict(Counter(r["pt"]["decision"] for r in rows)),
        "decisions_onnx": dict(Counter(r["onnx"]["decision"] for r in rows)),
        "decision_matches": sum(r["pt"]["decision"] == r["onnx"]["decision"] for r in rows),
        "passed": sum(not r["issues"] for r in rows),
        "issues": dict(Counter(key for r in rows for key in r["issues"])),
        "max_errors": {key: max((r["errors"][key] for r in rows if key in r["errors"]), default=None)
                       for key in LIMITS},
    }


def run(package, out, smoke):
    import onnxruntime as ort
    import torch

    os.environ.setdefault("YOLO_OFFLINE", "true")
    torch.set_num_threads(1 if smoke else 2)
    cv2.setNumThreads(1)
    options = ort.SessionOptions()
    options.intra_op_num_threads = torch.get_num_threads()
    options.inter_op_num_threads = 1
    manifest = json.loads(package.read("manifest.json"))
    validate_manifest(manifest)
    weights = package.read("best.pt")
    if sha256(weights) != WEIGHTS_HASH:
        raise ValueError("Unrecognized checkpoint")
    model = package.read(MODEL)
    if sha256(model) != manifest["model_sha256"] or len(model) != manifest["model_bytes"]:
        raise ValueError("ONNX file does not match export")
    image, box = (load_config(key, zipfile.Path(package, key + ".json")) for key in ("e8", "e7b"))
    net = load_detector(io.BytesIO(weights))
    session = ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
    pt = Capture(net.names, lambda x: net(x)[0])
    onnx = Capture(net.names, lambda x: torch.from_numpy(session.run(["predictions"], {"images": x.numpy()})[0]))
    images = manifest["images"][:2] if smoke else manifest["images"]
    rows = []
    for i, entry in enumerate(images, 1):
        data = package.read("images/" + entry["image"])
        if sha256(data) != entry["sha256"]:
            raise ValueError(entry["image"])
        frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(entry["image"])
        ref, alt = (predict_frame(frame, backend, image, .9, box_model=box) for backend in (pt, onnx))
        rows.append({**entry, "pt": ref, "onnx": alt, **compare(pt.dense, onnx.dense, ref, alt)})
        if i % 8 == 0:
            print(f"{i}/{len(images)}", flush=True)
    import ultralytics

    stats = summarize(rows)
    metrics = {"mode": "smoke" if smoke else "validation", "seed": SEED, "split": "val",
               "model_sha256": manifest["model_sha256"], "model_bytes": len(model),
               "weights_sha256": WEIGHTS_HASH, "config_sha256": CONFIG_HASHES,
               "runtime": {"device": "cpu", "python": platform.python_version(), "torch": torch.__version__,
                           "ultralytics": ultralytics.__version__, "onnxruntime": ort.__version__,
                           "opencv": cv2.__version__, "numpy": np.__version__},
               "limits": LIMITS, **stats}
    filename = "E11c_smoke.zip" if smoke else "E11c_results.zip"
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out / filename, "x", compression=zipfile.ZIP_DEFLATED) as result:
        result.writestr("metrics.json", json.dumps(metrics, indent=2, allow_nan=False))
        result.writestr("comparisons.json", json.dumps(rows, indent=2, allow_nan=False))
    print(json.dumps(stats, indent=2))
    print(f"Results: {out / filename}")
    if stats["passed"] != len(rows):
        raise SystemExit("Differences detected. Keep the ZIP for review.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=RUN / INPUTS)
    parser.add_argument("--out", type=Path, default=RUN)
    parser.add_argument("--smoke", action="store_true", help="Run only two examples")
    args = parser.parse_args()
    inputs, out = args.inputs.resolve(), args.out.resolve()
    result = out / ("E11c_smoke.zip" if args.smoke else "E11c_results.zip")
    if result.exists():
        parser.error(f"{result} already exists. Choose a fresh --out directory.")
    with zipfile.ZipFile(inputs) as package:
        run(package, out, args.smoke)


if __name__ == "__main__":
    main()
