"""Group-disjoint validation of E6. Run from the repository: python -m src.risk.evaluate_risk"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

from src.risk.alert_risk import (CANDIDATE, DISPLAY, METHODS, ROOT, TARGETS, fit_model,
                            image_features, score)
from src.data_tools.split_validation import image_category, make_groups

SOURCE = ROOT / "runs/uncertainty_analysis/e1_detection_details.csv"
EDA = ROOT / "reports/eda"


def validation():
    names = sorted(json.loads((EDA / "validation_split.json").read_text(encoding="utf-8"))["validation_images"])
    if len(names) != len(set(names)) or any(Path(s).name != s for s in names):
        raise ValueError("Invalid validation manifest")
    labels = [ROOT / "data/val/labels" / (Path(s).stem + ".txt") for s in names]
    if not all(p.is_file() for p in labels):
        raise FileNotFoundError("Missing validation labels")
    categories = np.array([image_category(p) for p in labels])
    cache = EDA / "train_phash.json"
    hashes = json.loads(cache.read_text(encoding="utf-8")) if cache.is_file() else {}
    if all(name in hashes for name in names):
        values = [int(hashes[s], 16) for s in names]
    else:
        import cv2
        values = []
        for name in names:
            img = cv2.imread(str(ROOT / "data/val/images" / name))
            if img is None:
                raise ValueError(f"Missing validation image {name}")
            values.append(int.from_bytes(cv2.img_hash.pHash(img).tobytes(), "big"))
    groups, _ = make_groups(values)
    return names, categories, np.asarray(groups)


def aggregate(d, names):
    """One row per image including no-detection images, with separate outcome columns."""
    ids = {name: i for i, name in enumerate(names)}
    if d.empty or d.image.isna().any():
        raise ValueError("Missing detection data or image names")
    image = d.image.map(lambda p: ids.get(PureWindowsPath(p).name))
    if image.isna().any() or not d.result.isin(["TP", "FP"]).all():
        raise ValueError("Unmapped image or unexpected TP/FP value")
    x = np.zeros((len(names), len(image_features([], [], []))))
    outcomes = np.zeros((len(names), 6))
    for i, rows in d.groupby(image, sort=False):
        c, k = rows.confidence.to_numpy(), rows.class_id.to_numpy()
        x[int(i)] = image_features(c, k, rows.u.to_numpy())
        tp = rows.result.to_numpy() == "TP"
        shown = c >= DISPLAY
        outcomes[int(i)] = (c[tp].max(initial=0), c[tp & (k == 1)].max(initial=0),
                            c[tp & (k == 0)].max(initial=0), shown.sum(), (shown & tp).sum(), len(c))
    return x, outcomes


def split_folds(categories, groups):
    fold = np.full(len(groups), -1)
    for j, (_, held) in enumerate(StratifiedGroupKFold(5).split(groups, categories, groups)):
        fold[held] = j
    if (fold < 0).any():
        raise ValueError("Unassigned image")
    return fold


def partitions(fold, j):
    held = fold == j
    cal = (fold == (j + 1) % 5) | (fold == (j + 2) % 5)
    return ~(held | cal), cal, held


def thresholds(scores, hit, positive, weights, target):
    """Largest threshold reaching target, counting positives without hits as missed."""
    order = np.flatnonzero(hit)
    order = order[np.argsort(-scores[order])]
    needed = np.ceil(target * weights[:, positive].sum(axis=1))
    if not len(order):
        return np.full(len(weights), np.inf)
    counts = np.cumsum(weights[:, order], axis=1)
    ok = (needed > 0) & (counts[:, -1] >= needed)
    idx = (counts >= needed[:, None]).argmax(axis=1)
    return np.where(ok, scores[order[idx]], np.inf)


def group_weights(fold, groups, repeats, seed):
    """Paired cluster bootstrap within each fold. Row zero is the original sample."""
    rng = np.random.default_rng(seed)
    w = np.ones((repeats + 1, len(groups)), dtype=np.int32)
    for j in np.unique(fold):
        idx = fold == j
        ids, local = np.unique(groups[idx], return_inverse=True)
        counts = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=repeats)
        w[1:, idx] = counts[:, local]
    return w


def rate(mask, denom):
    return float(mask[denom].mean()) if denom.any() else None


def metrics(alert, pos, cats, out):
    best, fire, smoke, shown, right, _ = out.T
    hit = best >= CANDIDATE
    return dict(false_alarms=int(alert[~pos].sum()), fpr=rate(alert, ~pos),
                recall=rate(alert & hit, pos), image_recall=rate(alert, pos),
                fire_recall=rate(alert & (fire >= CANDIDATE), np.isin(cats, ["fire", "both"])),
                smoke_recall=rate(alert & (smoke >= CANDIDATE), np.isin(cats, ["smoke", "both"])),
                fire_only=rate(alert & hit, cats == "fire"), smoke_only=rate(alert & hit, cats == "smoke"),
                visible_recall=rate(alert & (right > 0), pos),
                box_precision=float(right[alert].sum() / shown[alert].sum()) if shown[alert].sum() else None,
                alerts_without_visible_box=int((alert & (shown == 0)).sum()))


def interval(values):
    valid = values[1:][np.isfinite(values[1:])]
    return {"estimate": float(values[0]), "valid": len(valid),
            "ci95": np.quantile(valid, [.025, .975]).tolist() if len(valid) else None}


def evaluate(x, out, cats, groups, repeats=2000, seed=3407):
    fold = split_folds(cats, groups)
    pos = cats != "background"
    hit = out[:, 0] >= CANDIDATE
    eligible = x[:, 0] >= CANDIDATE
    if (hit & ~pos).any() or (out[:, 0] > x[:, 0]).any():
        raise ValueError("Inconsistent validation outcomes")
    w = group_weights(fold, groups, repeats, seed)
    denominators = np.column_stack([w[:, ~pos].sum(1), w[:, pos].sum(1)]).astype(float)
    denominators[denominators == 0] = np.nan
    results = {"images": len(pos), "positive": int(pos.sum()), "negative": int((~pos).sum()),
               "no_detection": int((out[:, 5] == 0).sum()), "detections": int(out[:, 5].sum()),
               "candidate": CANDIDATE, "display": DISPLAY, "recall_ceiling": rate(hit, pos),
               "groups": len(set(groups)), "largest_group": int(np.bincount(groups).max()),
               "fold_sizes": np.bincount(fold).tolist(), "bootstrap": repeats, "seed": seed,
               "sklearn": sklearn.__version__, "models": {}, "paired": {}}
    rows = {"group": groups, "fold": fold, "category": cats, "best_tp": out[:, 0],
            "eligible": eligible, "max_conf": x[:, 0]}
    samples, curves = {}, {}
    demo = None
    for method in METHODS:
        scores = np.zeros(len(pos))
        sampled = {t: np.zeros((len(w), 2)) for t in TARGETS}
        thresholds_by_fold = {t: [] for t in TARGETS}
        for j in range(5):
            train, cal, held = partitions(fold, j)
            model = fit_model(x, pos, train, method)
            model["thresholds"] = {}
            q = score(model, x)
            scores[held] = q[held]
            for target in TARGETS:
                ts = thresholds(q[cal], hit[cal], pos[cal], w[:, cal], target)
                if not np.isfinite(ts[0]):
                    raise ValueError(f"Calibration recall {target} infeasible at fold {j}")
                model["thresholds"][str(target)] = float(ts[0])
                thresholds_by_fold[target].append(float(ts[0]))
                # A bootstrap draw can lack attainable recall. Count and omit it, never loosen the target.
                for col, subset in enumerate((held & ~pos, held & hit)):
                    count = ((q[subset] >= ts[:, None]) * w[:, subset]).sum(axis=1)
                    sampled[target][:, col] += np.where(np.isfinite(ts), count, np.nan)
            if method == "context_u" and j == 0:
                demo = dict(model, fit_folds=[3, 4], calibration_folds=[1, 2], held_fold=0,
                            display=DISPLAY, status="research_demo")
        rows[method] = scores
        result = {"brier_on_candidates": float(np.mean((scores[eligible] - pos[eligible]) ** 2))}
        for t in TARGETS:
            alert = eligible & (scores >= np.array(thresholds_by_fold[t])[fold])
            rows[f"{method}_{t}"] = alert
            m = metrics(alert, pos, cats, out)
            samples[method, t] = sampled[t] / denominators
            assert np.allclose(samples[method, t][0], [m["fpr"], m["recall"]])
            # Retrospective curve only. This threshold must never be used by the demo.
            cut = thresholds(scores, hit, pos, w, t)
            fp = ((scores[~pos] >= cut[:, None]) * w[:, ~pos]).sum(axis=1)
            curves[method, t] = np.where(np.isfinite(cut), fp / denominators[:, 0], np.nan)
            matched = metrics(eligible & (scores >= cut[0]), pos, cats, out)
            result[str(t)] = dict(m, review=int((eligible & ~alert).sum()),
                                  thresholds=thresholds_by_fold[t], target_met=m["recall"] >= t,
                                  retrospective_curve=matched)
        results["models"][method] = result
    for reference in ("confidence", "context"):
        for t in TARGETS:
            delta = samples[reference, t] - samples["context_u", t]
            results["paired"][f"{reference}_vs_context_u_{t}"] = {
                "fpr_reduction": interval(delta[:, 0]), "recall_change": interval(-delta[:, 1]),
                "retrospective_fpr_reduction": interval(curves[reference, t] - curves["context_u", t])}
    return results, pd.DataFrame(rows), demo

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=SOURCE)
    cli.add_argument("--out", type=Path, default=ROOT / "runs/e6")
    cli.add_argument("--bootstrap", type=int, default=2000)
    args = cli.parse_args()
    if args.bootstrap < 1:
        cli.error("--bootstrap must be positive")
    if args.out.exists() and any(args.out.iterdir()):
        cli.error("Output directory is not empty. Choose another --out.")
    names, cats, groups = validation()
    d = pd.read_csv(args.input, usecols=["image", "confidence", "class_id", "u", "result"])
    x, out = aggregate(d, names)
    report, rows, demo = evaluate(x, out, cats, groups, args.bootstrap)
    report["input_sha256"] = hashlib.sha256(args.input.read_bytes()).hexdigest()
    rows.insert(0, "image", names)
    args.out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.out / "predictions.csv", index=False)
    for name, obj in (("metrics", report), ("demo", demo)):
        (args.out / f"{name}.json").write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for method, info in report["models"].items():
        for t in TARGETS:
            m = info[str(t)]
            print(f"{method:12} target={t} R={m['recall']:.4f} FPR={m['fpr']:.4f} FP={m['false_alarms']}")
    print(args.out)


if __name__ == "__main__":
    main()
