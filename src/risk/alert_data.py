"""Create the local YOLO11n validation reference for E8."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.alert_risk import ROOT
from src.evaluate_risk import aggregate, validation

BASELINE = ROOT / "runs/baseline/baseline_yolo11n_ket_qua/best.pt"
BASELINE_CACHE = ROOT / "runs/e8/baseline_val.npz"


def sha256(path):
    data = path.read_bytes()
    if path.suffix in {".csv", ".json"}:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def infer(weights, folder, names, device, batch):
    """Apply the same E1 letterbox, NMS and TP matching to an explicit manifest."""
    import torch
    from src.analyze_uncertainty import collect

    items = []
    for name in names:
        if Path(name).name != name:
            raise ValueError("Expected image basenames")
        label = folder / "labels" / (Path(name).stem + ".txt")
        rows = [line.split() for line in label.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        items.append((folder / "images" / name, np.asarray(rows, dtype=np.float32).reshape(-1, 5)))
    r = collect(weights, items, 640, torch.device(device), batch)
    baseline = weights == BASELINE
    if r["is_edl"] != (None if baseline else "beta"):
        raise ValueError("Unexpected detector variant")
    d = pd.DataFrame({"image": np.asarray(names)[r["img"]], "confidence": r["conf"],
                      "class_id": r["cls"], "result": np.where(r["tp"], "TP", "FP"),
                      "u": 1.0 if baseline else r["beta_u"]})
    return aggregate(d, names)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=BASELINE_CACHE)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--batch", type=int, default=8)
    args = cli.parse_args()
    dest = args.out.resolve()
    if dest.exists() or dest.suffix != ".npz" or args.batch < 1:
        cli.error("Use a fresh .npz path and positive batch size")
    names, _, _ = validation()
    x, outcomes = infer(BASELINE, ROOT / "data/val", names, args.device, args.batch)
    dest.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(dest, names=names, x=x, outcomes=outcomes, checkpoint=sha256(BASELINE))
    print(dest)
