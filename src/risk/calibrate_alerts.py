"""E8: learn image-level decision thresholds without splitting near-duplicate groups."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.risk.alert_data import BASELINE, BASELINE_CACHE, sha256
from src.risk.alert_risk import CANDIDATE, DISPLAY, ROOT, TARGETS, WEIGHTS, fit_model, score
from src.risk.evaluate_risk import (SOURCE, aggregate, group_weights, interval, metrics,
                               partitions, split_folds, validation)

TARGET = .90
MARGIN = .02
SEED = 3407
REPEATS = 2000
# Detector, features, use the additional group-weighted constraint.
POLICIES = {"baseline": ("baseline", "confidence", True),
            "confidence": ("beta", "confidence", True),
            "context": ("beta", "context", True),
            "e6": ("beta", "context_u", False),
            "e8": ("beta", "context_u", True)}


def quantiles(scores, hit, pos, weights, target):
    """Largest threshold reaching weighted recall. Zero-hit positives stay in the denominator."""
    ids = np.flatnonzero(hit)
    if not len(ids):
        return np.full(len(weights), np.inf)
    ids = ids[np.argsort(-scores[ids])]
    needed = weights[:, pos].sum(axis=1) * target
    cdf = np.cumsum(weights[:, ids], axis=1)
    reached = cdf >= needed[:, None] - 1e-10
    return np.where((needed > 0) & reached[:, -1], scores[ids[reached.argmax(1)]], np.inf)


def calibrate(q, hit, pos, groups, weights, target, balanced):
    """Enforce raw and group-weighted recall simultaneously, flag infeasible draws."""
    if np.any(hit & ~pos) or np.any(q[hit] <= 0):
        raise ValueError("Invalid hit mask")
    plain = quantiles(q, hit, pos, weights, target)
    if not balanced:
        return plain
    _, idx, counts = np.unique(groups, return_inverse=True, return_counts=True)
    adjusted = weights / np.sqrt(counts[idx])
    grouped = quantiles(q, hit, pos, adjusted, target + MARGIN)
    return np.where(np.isfinite(plain) & np.isfinite(grouped), np.minimum(plain, grouped), np.inf)


def train_policy(data, pos, groups, train, cal, policy, weights, target=TARGET):
    detector, method, balanced = POLICIES[policy]
    x, out = data[detector]
    if np.intersect1d(groups[train], groups[cal]).size:
        raise ValueError("Training and calibration must have disjoint groups")
    model = fit_model(x, pos, train, method)
    q = score(model, x)
    cuts = calibrate(q[cal], out[cal, 0] >= CANDIDATE, pos[cal], groups[cal],
                     weights[:, cal], target, balanced)
    if not np.isfinite(cuts[0]):
        raise ValueError(f"Infeasible calibration for {policy}, target {target}")
    model.update(thresholds={str(target): float(cuts[0])}, policy=policy,
                 weighted_target=target + MARGIN if balanced else None, display=DISPLAY)
    return model, q, cuts


def summary(alarms, q, cats, out):
    pos = cats != "background"
    m = metrics(alarms, pos, cats, out)
    hit = out[:, 0] >= CANDIDATE
    return dict(m, target_met=m["recall"] >= TARGET, review=int(((q > 0) & ~alarms).sum()),
                no_candidate=int((q == 0).sum()), missed_no_correct_candidate=int((pos & ~hit).sum()),
                missed_by_gate=int((hit & ~alarms).sum()), recall_ceiling=float(hit[pos].mean()))


def boot_counts(q, cut, hit, pos, weights):
    """Reapply a separately calibrated threshold to each held-out bootstrap sample."""
    results = np.zeros((len(weights), 2))
    for col, mask in enumerate((~pos, hit)):
        results[:, col] = ((q[mask] >= cut[:, None]) * weights[:, mask]).sum(1)
    results[~np.isfinite(cut)] = np.nan
    return results


def paired(counts, weights, pos):
    denom = np.column_stack((weights[:, ~pos].sum(1), weights[:, pos].sum(1))).astype(float)
    denom[denom == 0] = np.nan
    rates = {k: v / denom for k, v in counts.items()}
    paired_stats = {}
    for ref in rates:
        if ref != "e8":
            diff = rates["e8"] - rates[ref]
            paired_stats[ref] = {"fpr_reduction": interval(-diff[:, 0]),
                                 "recall_change": interval(diff[:, 1])}
    return dict(e8_fpr=interval(rates["e8"][:, 0]), e8_recall=interval(rates["e8"][:, 1]),
                e8_vs=paired_stats)


def cross_validate(data, cats, groups, fold, repeats=REPEATS):
    pos = cats != "background"
    weights = group_weights(fold, groups, repeats, SEED)
    counts = {}
    table = {}
    rows = {"group": groups, "fold": fold, "category": cats, "best_tp": data["beta"][1][:, 0]}
    for name, (detector, _, _) in POLICIES.items():
        out = data[detector][1]
        hit = out[:, 0] >= CANDIDATE
        scores = np.zeros(len(pos))
        alarms = np.zeros(len(pos), bool)
        details = []
        counts[name] = np.zeros((len(weights), 2))
        for j in range(5):
            train, cal, held = partitions(fold, j)
            model, q, cut = train_policy(data, pos, groups, train, cal, name, weights)
            scores[held] = q[held]
            alarms[held] = q[held] >= cut[0]
            details.append(dict(fold=j, threshold=model["thresholds"][str(TARGET)],
                                **summary(alarms[held], q[held], cats[held], out[held])))
            counts[name] += boot_counts(q[held], cut, hit[held], pos[held], weights[:, held])
        table[name] = dict(summary(alarms, scores, cats, out), folds=details)
        rows[name + "_score"] = scores
        rows[name + "_alert"] = alarms
    return {"models": table, "paired": paired(counts, weights, pos),
            "bootstrap": repeats, "seed": SEED}, pd.DataFrame(rows)


def freeze(data, cats, groups, fold):
    """Final models use folds 2-4 for fitting, folds 0-1 for calibration."""
    cal = fold < 2
    train = ~cal
    models = {}
    for name in POLICIES:
        for target in TARGETS:
            model, _, _ = train_policy(data, cats != "background", groups, train, cal, name,
                                       np.ones((1, len(cats))), target)
            if name in models:
                model["thresholds"].update(models[name]["thresholds"])
            models[name] = model
    return dict(models=models, train_folds=[2, 3, 4], calibration_folds=[0, 1],
                primary="e8", target=TARGET, margin=MARGIN, candidate=CANDIDATE,
                display=DISPLAY, seed=SEED)


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--baseline", type=Path, default=BASELINE_CACHE)
    cli.add_argument("--input", type=Path, default=SOURCE)
    cli.add_argument("--manifest", type=Path, default=ROOT / "runs/e8/clean.csv")
    cli.add_argument("--out", type=Path, default=ROOT / "runs/e8/validation")
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Choose a new output directory")
    names, cats, groups = validation()
    fold = split_folds(cats, groups)
    with np.load(args.baseline, allow_pickle=False) as base:
        if list(base["names"]) != names or base["checkpoint"] != sha256(BASELINE):
            raise ValueError("Baseline cache mismatch")
        data = {"baseline": (base["x"], base["outcomes"])}
    data["beta"] = aggregate(pd.read_csv(args.input), names)
    report, rows = cross_validate(data, cats, groups, fold)
    locked = freeze(data, cats, groups, fold)
    locked.update(checkpoints={"baseline": sha256(BASELINE), "beta": sha256(WEIGHTS)},
                  e1_csv=sha256(args.input), baseline_cache=sha256(args.baseline),
                  manifest_sha256=sha256(args.manifest), imgsz=640, nms_iou=.7, nms_conf=.001)
    rows.insert(0, "image", names)
    args.out.mkdir(parents=True)
    (args.out / "clean.csv").write_bytes(args.manifest.read_bytes())
    save_json(args.out / "validation.json", report)
    save_json(args.out / "locked.json", locked)
    save_json(args.out / "demo.json", locked["models"]["e8"])
    rows.to_csv(args.out / "validation.csv", index=False)
    for name, result in report["models"].items():
        print(name, result["recall"], result["false_alarms"], result["fpr"])


if __name__ == "__main__":
    main()
