"""E7b validation: post-NMS context with and without image-level risk."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.risk import box_context
from src.risk.alert_risk import CANDIDATE, DISPLAY, ROOT, TARGETS, fit_model, score
from src.risk.box_features import CACHE
from src.risk.evaluate_boxes import compare, matched_pairs
from src.risk.evaluate_risk import (SOURCE, aggregate, group_weights, interval, metrics, partitions,
                               split_folds, thresholds, validation)

CONTRASTS = (("joint_u", "confidence"), ("joint_u", "neck"), ("joint_u", "joint"),
             ("joint_u", "spatial"), ("spatial", "neck"))


def check_reference(rows, data, names, fold):
    im, cls = data[:, :2].astype(int).T
    if (len(rows) != len(im) or not np.array_equal(rows.image, np.asarray(names)[im])
            or not np.array_equal(rows.fold, fold[im]) or not np.array_equal(rows.cls, cls)
            or not np.array_equal(rows.tp, data[:, 4].astype(bool))
            or not np.allclose(1 - rows.one_minus_confidence, data[:, 2], rtol=0, atol=1e-7)
            or not np.allclose(rows.u, data[:, 3], rtol=0, atol=1e-7)):
        raise ValueError("Reference E7 rows do not match cache, labels or held folds")


def maximum(images, values, n):
    result = np.zeros(n)
    np.maximum.at(result, images, values)
    return result


def evaluate_alerts(im, cls, c, tp, image_x, box_u, cats, fold, weights, e6_x):
    """Refit on two folds for each split. No E7 out-of-fold scores enter calibration."""
    n = len(cats)
    pos = cats != "background"
    shown = c >= DISPLAY
    best = maximum(im, c * tp, n)
    outcomes = np.column_stack((best, maximum(im, c * tp * (cls == 1), n),
                                maximum(im, c * tp * (cls == 0), n),
                                np.bincount(im[shown], minlength=n),
                                np.bincount(im[shown & tp], minlength=n),
                                np.bincount(im, minlength=n)))
    hit = best >= CANDIDATE
    methods = ("e6", "max_joint_u")
    predictions = {m: np.zeros(n) for m in methods}
    cuts = {(m, t): [] for m in methods for t in TARGETS}
    counts = {(m, t): np.zeros((len(weights), 2)) for m in methods for t in TARGETS}
    for j in range(5):
        train, cal, held = partitions(fold, j)
        # E6 uses runner-up scores down to 0.001. Preserve its original feature set.
        e6 = fit_model(e6_x, pos, train, "context_u")
        model = box_context.fit(im, image_x, box_u, pos, tp, train, "joint_u")
        box_prob = 1 - box_context.predict(model, im, image_x, box_u)
        for name, scores in zip(methods, (score(e6, e6_x), maximum(im, box_prob, n))):
            predictions[name][held] = scores[held]
            for target in TARGETS:
                cut = thresholds(scores[cal], hit[cal], pos[cal], weights[:, cal], target)
                if not np.isfinite(cut[0]):
                    raise ValueError("Calibration target infeasible")
                cuts[name, target].append(float(cut[0]))
                for col, mask in enumerate((held & ~pos, held & hit)):
                    total = ((scores[mask] >= cut[:, None]) * weights[:, mask]).sum(1)
                    counts[name, target][:, col] += np.where(np.isfinite(cut), total, np.nan)
    result = {}
    for t in TARGETS:
        table = {}
        for name, values in predictions.items():
            alarm = values >= np.asarray(cuts[name, t])[fold]
            table[name] = dict(metrics(alarm, pos, cats, outcomes), thresholds=cuts[name, t],
                               review=int(((image_x[:, 0] >= CANDIDATE) & ~alarm).sum()))
        diff = counts["e6", t] - counts["max_joint_u", t]
        table["fpr_reduction"] = interval(diff[:, 0] / weights[:, ~pos].sum(1))
        table["recall_change"] = interval(-diff[:, 1] / weights[:, pos].sum(1))
        result[str(t)] = table
    return result


def evaluate(data, cats, groups, fold, reference, repeats, e6_x):
    im, cls = data[:, :2].astype(int).T
    c, u, truth = data[:, 2:5].astype(float).T
    tp = truth.astype(bool)
    pos = cats != "background"
    if (tp & ~pos[im]).any():
        raise ValueError("TP on a negative image")
    image_x, box_x = box_context.inputs(im, c, cls, data[:, 5:11], u, len(cats))
    box_u = np.column_stack((box_x, np.log(u)))
    risks = {"confidence": 1-c, "neck": reference.neck.to_numpy(), "u": u}
    for method in ("spatial", "joint", "joint_u"):
        x = box_u if method == "joint_u" else box_x
        risks[method] = np.zeros(len(im))
        for j in range(5):
            train = fold != j
            held = ~train[im]
            model = box_context.fit(im, image_x, x, pos, tp, train, method)
            risks[method][held] = box_context.predict(model, im[held], image_x, x[held])
            if j == 0 and method == "joint_u":
                demo = dict(model, held_fold=j, status="research_demo")
    weights = group_weights(fold, groups, repeats, 3407)
    i, j = matched_pairs(c, cls, tp, fold[im])
    parts = {"all": c[i] >= 0, "smoke": cls[i] == 0, "fire": cls[i] == 1,
             "conf_ge_0.1": c[i] >= .1, "smoke_ge_0.1": (cls[i] == 0) & (c[i] >= .1),
             "conf_ge_0.25": c[i] >= .25, "background_fp": ~pos[im[i]],
             "different_groups": groups[im[i]] != groups[im[j]]}
    report = {"candidate": CANDIDATE, "bootstrap": repeats, "seed": 3407, "boxes": len(im),
              "models": {}, "conditional": {}}
    for name, r in risks.items():
        report["models"][name] = {"auroc_fp": float(roc_auc_score(~tp, r)),
                                  "brier": float(np.mean((r - ~tp)**2))}
    for name, use in parts.items():
        if not use.any():
            continue
        report["conditional"][name] = {
            "pairs": int(use.sum()), "distinct_fp_images": len(np.unique(im[i[use]])),
            "distinct_tp_images": len(np.unique(im[j[use]])),
            **compare(risks, i[use], j[use], im, weights, CONTRASTS)}
    report["alerts"] = evaluate_alerts(im, cls, c, tp, image_x, box_u, cats, fold, weights, e6_x)
    rows = reference[["image", "fold", "cls", "tp", "one_minus_confidence"]].copy()
    for name in ("spatial", "joint", "joint_u"):
        rows[name] = risks[name]
    return report, rows, demo


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=CACHE)
    cli.add_argument("--reference", type=Path, default=ROOT / "reports/model/e7/scores.csv")
    cli.add_argument("--detections", type=Path, default=SOURCE)
    cli.add_argument("--out", type=Path, default=ROOT / "runs/e7b")
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Choose a fresh output directory")
    names, cats, groups = validation()
    fold = split_folds(cats, groups)
    reference = pd.read_csv(args.reference)
    with np.load(args.cache, allow_pickle=False) as f:
        if list(f["names"]) != names or f["candidate"] != CANDIDATE:
            raise ValueError("Validation manifest or candidate threshold changed")
        data = f["data"]
    check_reference(reference, data, names, fold)
    detections = pd.read_csv(args.detections, usecols=["image", "confidence", "class_id", "u", "result"])
    e6_x, _ = aggregate(detections, names)
    subset = detections[detections.confidence >= CANDIDATE]
    if (len(subset) != len(data) or not np.allclose(subset.confidence, data[:, 2], atol=1e-5)
            or not np.array_equal(subset.class_id, data[:, 1])
            or not np.array_equal(subset.result == "TP", data[:, 4].astype(bool))
            or not np.array_equal(subset.image.str.replace("\\", "/", regex=False).str.split("/").str[-1],
                                  reference.image)):
        raise ValueError("E6 and E7 detections are not aligned")
    report, rows, demo = evaluate(data, cats, groups, fold, reference, repeats=1000, e6_x=e6_x)
    args.out.mkdir(parents=True)
    for name, obj in (("metrics", report), ("demo", demo)):
        (args.out / f"{name}.json").write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    rows.to_csv(args.out / "scores.csv", index=False)
    print(report["conditional"]["all"])


if __name__ == "__main__":
    main()
