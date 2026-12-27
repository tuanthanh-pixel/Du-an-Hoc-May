"""E7. Measure FP risk within class and confidence bins, evaluated on unseen pHash groups."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.risk.alert_risk import CANDIDATE, ROOT
from src.risk.box_features import CACHE
from src.risk.evaluate_risk import group_weights, interval, split_folds, validation


def matched_pairs(c, cls, tp, folds):
    """Pairs must share class, 0.01 confidence bin and held-out model."""
    bins = np.minimum(99, np.floor(100 * c.astype(float)).astype(int))
    pairs = []
    keys = (folds * 2 + cls) * 100 + bins
    for key in np.unique(keys):
        right = np.flatnonzero((keys == key) & tp)
        wrong = np.flatnonzero((keys == key) & ~tp)
        if right.size and wrong.size:
            pairs.append((np.repeat(wrong, len(right)), np.tile(right, len(wrong))))
    if not pairs:
        raise ValueError("No matched TP/FP pairs")
    return np.hstack(pairs)


def concordance(scores, i, j):
    return (scores[i] > scores[j]).astype(float) + .5 * (scores[i] == scores[j])


def compare(scores, i, j, im, weights, contrasts=None):
    """Paired image-cluster bootstrap of the conditional AUROC differences, models held fixed."""
    names = list(scores)
    wins = np.column_stack([concordance(s, i, j) for s in scores.values()])
    auc = np.empty((len(weights), len(names)))
    for a in range(0, len(weights), 32):
        b = min(a+32, len(weights))
        w = weights[a:b, im[i]] * weights[a:b, im[j]]
        denom = w.sum(1, keepdims=True).astype(float)
        denom[denom == 0] = np.nan
        auc[a:b] = (w.astype(float) @ wins) / denom
    table = {name: interval(auc[:, k]) for k, name in enumerate(names)}
    if contrasts is None:
        contrasts = (("neck", "confidence"), ("neck_u", "confidence"), ("neck_u", "neck"),
                     ("geometry", "confidence"))
    for a, b in contrasts:
        table[f"{a}_minus_{b}"] = interval(auc[:, names.index(a)] - auc[:, names.index(b)])
    return table


def box_inputs(c, cls, geometry, neck):
    z = logit(np.clip(np.asarray(c, dtype=float), 1e-8, 1-1e-8))
    base = np.column_stack((z, cls, z * cls))
    geo = np.column_stack((base, geometry))
    return {"class": base, "geometry": geo, "neck": np.column_stack((geo, neck))}


def analyze(data, fold, groups, repeats=1000):
    im, cls = data[:, :2].astype(int).T
    c, u, tp_raw = data[:, 2:5].astype(float).T
    tp = tp_raw.astype(bool)
    if not np.isfinite(data).all() or (c < np.float32(CANDIDATE)).any() or (u <= 0).any():
        raise ValueError("Invalid box data")
    features = box_inputs(c, cls, data[:, 5:11], data[:, 11:])
    features["neck_u"] = np.column_stack((features["neck"], np.log(u)))
    risks = {"confidence": 1-c, "u": u}
    demo = None
    for name, x in features.items():
        risk = np.zeros(len(im))
        for j in range(5):
            held = fold[im] == j
            lr = LogisticRegression(C=.1, max_iter=1000, solver="lbfgs")
            lr.fit(x[~held], ~tp[~held])
            risk[held] = lr.predict_proba(x[held])[:, 1]
            if name == "neck" and j == 0:
                demo = {"method": name, "held_fold": 0, "candidate": CANDIDATE,
                        "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}
        risks[name] = risk
    i, j = matched_pairs(c, cls, tp, fold[im])
    weights = group_weights(fold, groups, repeats, 3407)
    report = {"candidate": CANDIDATE, "boxes": len(c), "tp": int(tp.sum()), "fp": int((~tp).sum()),
              "groups": len(set(groups)), "bootstrap": repeats, "models": {}, "conditional": {}}
    for name, r in risks.items():
        report["models"][name] = {"auroc_fp": float(roc_auc_score(~tp, r)),
                                  "brier": float(np.mean((r - ~tp)**2))}
    for name, use in (("all", c[i] >= 0), ("conf_ge_0.1", c[i] >= .1),
                      ("smoke", cls[i] == 0), ("fire", cls[i] == 1)):
        report["conditional"][name] = {"pairs": int(use.sum()),
                                       **compare(risks, i[use], j[use], im, weights)}
    rows = pd.DataFrame(dict(image_id=im, fold=fold[im], cls=cls, tp=tp, **risks))
    return report, rows.rename(columns={"confidence": "one_minus_confidence"}), demo


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=CACHE)
    cli.add_argument("--out", type=Path, default=ROOT / "runs/e7/eval")
    args = cli.parse_args()
    names, cats, groups = validation()
    fold = split_folds(cats, groups)
    with np.load(args.cache, allow_pickle=False) as f:
        if list(f["names"]) != names or f["candidate"] != CANDIDATE:
            raise ValueError("Validation manifest or candidate threshold changed")
        report, rows, demo = analyze(f["data"], fold, groups)
    rows["image"] = np.asarray(names)[rows.pop("image_id")]
    args.out.mkdir(parents=True, exist_ok=False)
    rows.to_csv(args.out / "scores.csv", index=False)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    (args.out / "demo.json").write_text(json.dumps(demo, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(report["conditional"]["all"])


if __name__ == "__main__":
    main()
