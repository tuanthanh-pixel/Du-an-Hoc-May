"""One final assessment of frozen E8 policies. Never fit a model or threshold here."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.risk.alert_data import BASELINE, infer, sha256
from src.risk.alert_risk import CANDIDATE, DISPLAY, ROOT, WEIGHTS, score
from src.risk.calibrate_alerts import (POLICIES, REPEATS, SEED, TARGET, boot_counts, paired,
                                  save_json, summary)
from src.data_tools.clean_manifest import build
from src.risk.evaluate_risk import group_weights
from src.data_tools.split_validation import image_category


def evaluate_locked(locked, data, cats, groups, repeats=REPEATS):
    """Bootstrap test groups only. The decision thresholds remain fixed."""
    pos = cats != "background"
    w = group_weights(np.zeros(len(cats), int), groups, repeats, SEED)
    counts, results = {}, {}
    rows = {"category": cats}
    for key, (_, out) in data.items():
        rows[key + "_best_tp"] = out[:, 0]
        rows[key + "_fire_tp"] = out[:, 1]
        rows[key + "_smoke_tp"] = out[:, 2]
    for name, (detector, _, _) in POLICIES.items():
        model = locked["models"][name]
        x, out = data[detector]
        q = score(model, x)
        cut = model["thresholds"][str(TARGET)]
        if not 0 < cut <= 1 or model["policy"] != name:
            raise ValueError("Invalid frozen decision policy")
        a = q >= cut
        rows[name + "_score"] = q
        rows[name + "_alert"] = a
        counts[name] = boot_counts(q, np.full(len(w), cut), out[:, 0] >= CANDIDATE, pos, w)
        results[name] = dict(summary(a, q, cats, out), threshold=cut)
    return dict(images=len(cats), groups=len(np.unique(groups)), positives=int(pos.sum()),
                negatives=int((~pos).sum()), models=results, paired=paired(counts, w, pos),
                seed=SEED, bootstrap=repeats), pd.DataFrame(rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--locked", type=Path, default=ROOT / "reports/e8/locked.json")
    cli.add_argument("--out", type=Path, default=ROOT / "runs/e8/final")
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--batch", type=int, default=8)
    args = cli.parse_args()
    if args.out.exists() or args.batch < 1:
        cli.error("Use a fresh output directory and positive batch size")
    locked = json.loads(args.locked.read_text(encoding="utf-8"))
    manifest = args.locked.with_name("clean.csv")
    weights = {"baseline": BASELINE, "beta": WEIGHTS}
    if (locked["target"] != TARGET or locked["candidate"] != CANDIDATE or locked["display"] != DISPLAY
            or (locked["imgsz"], locked["nms_iou"], locked["nms_conf"]) != (640, .7, .001)
            or locked["manifest_sha256"] != sha256(manifest)
            or any(locked["checkpoints"][k] != sha256(v) for k, v in weights.items())):
        raise ValueError("Protocol, manifest or checkpoint changed after calibration")
    selected = pd.read_csv(manifest)
    if not selected.equals(build()):
        raise ValueError("Test manifest differs from the pHash exclusion rule")
    names = selected.image.tolist()
    root = ROOT / "data/test"
    lab = [root / "labels" / (Path(name).stem + ".txt") for name in names]
    if not all(f.is_file() for f in lab):
        raise FileNotFoundError("Missing D-Fire test labels")
    cats = np.array([image_category(p) for p in lab])
    args.out.mkdir(parents=True)
    data = {}
    for key, path in weights.items():
        x, outcomes = infer(path, root, names, args.device, args.batch)
        data[key] = x, outcomes
        np.savez_compressed(args.out / (key + ".npz"), x=x, outcomes=outcomes, names=names)
    results, rows = evaluate_locked(locked, data, cats, selected.group.to_numpy())
    results.update(lock_sha256=sha256(args.locked), device=args.device, batch=args.batch)
    save_json(args.out / "metrics.json", results)
    pd.concat([selected, rows], axis=1).to_csv(args.out / "predictions.csv", index=False)
    for name, m in results["models"].items():
        print(name, m["recall"], m["false_alarms"], m["fpr"])


if __name__ == "__main__":
    main()
