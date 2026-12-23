"""E8b. Compare means and disagreement on identical validation candidates."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from src.alert_data import sha256
from src.alert_risk import CANDIDATE, DISPLAY, ROOT
from src.box_context import inputs
from src.calibrate_alerts import SEED, TARGET, boot_counts, calibrate, summary
from src.ensemble import extract
from src.evaluate_boxes import compare, matched_pairs
from src.evaluate_context import maximum
from src.evaluate_risk import group_weights, interval, partitions, split_folds, validation
from src.report_ensemble import markdown
from src.train_ensemble import RUN, SEEDS, checkpoint

SIGNALS = ("score_std", "iou_spread", "missing")
CONTRASTS = (("C", "B"), ("E", "D"))


def probability(x, y, train, penalty_c=1.):
    # Constant columns add no evidence. Removing them also makes the null
    # ablation reproducible down to ties in the FP/TP ranking.
    keep = np.ptp(x[train], axis=0) > 0
    if not keep.any():
        return np.full(len(x), y[train].mean())
    z = np.ascontiguousarray(x[:, keep])
    lr = LogisticRegression(C=penalty_c, max_iter=1000).fit(z[train], y[train])
    return lr.predict_proba(z)[:, 1]


def features(data, n):
    im, cls = data[:, :2].astype(int).T
    c = data[:, 2]
    tp = data[:, 3].astype(bool)
    image, box = inputs(im, c, cls, data[:, 4:10], np.ones(len(c)), n)
    shown = c >= DISPLAY
    outcomes = np.column_stack((maximum(im, c*tp, n), maximum(im, c*tp*(cls == 1), n),
                                maximum(im, c*tp*(cls == 0), n),
                                np.bincount(im[shown], minlength=n),
                                np.bincount(im[shown & tp], minlength=n),
                                np.bincount(im, minlength=n)))
    # Fixed units for L2 regularization. Do not estimate scaling on held folds.
    u = data[:, 10:13] * [10, 5, 3]
    top = np.zeros((n, 3))
    order = np.argsort(-c, kind="stable")
    ids = order[np.unique(im[order], return_index=True)[1]]
    top[im[ids]] = u[ids]
    return image, box, top, u, outcomes


def evaluate(data, cats, groups, fold, weights, single):
    if any(len(np.unique(fold[groups == g])) != 1 for g in np.unique(groups)):
        raise ValueError("A pHash group spans multiple folds")
    im, cls = data[:, :2].astype(int).T
    c, tp = data[:, 2], data[:, 3].astype(bool)
    pos = cats != "background"
    image, box, top, u, outcomes = features(data, len(pos))
    eligible = image[:, 0] >= CANDIDATE
    hit = outcomes[:, 0] >= CANDIDATE
    risks, policies, counts, scores = {}, {}, {}, {}
    if not single:
        risks["u_only"] = np.zeros(len(im))
    for key in ("A" if single else "BCDE"):
        context = key in "DE"
        extra = key in "CE"
        x = image[:, 1:7] if context else image[:, 1:2]
        z = box if context else box[:, :1]
        if extra:
            x, z = np.column_stack((x, top)), np.column_stack((z, u))
        risks[key] = np.zeros(len(im))
        alarms = np.zeros(len(pos), bool)
        held_q = np.zeros(len(pos))
        counts[key] = np.zeros((len(weights), 2))
        details = []
        for j in range(5):
            train, cal, held = partitions(fold, j)
            q = image[:, 0]
            if context or extra:
                q = np.where(eligible, probability(x, pos, train & eligible), 0.)
            # Context models factor TP probability as in E7b. C uses just
            # logit(mean confidence) and the three disagreement measurements.
            p = c
            if context:
                p = q[im] * probability(z, tp, (train & pos)[im], penalty_c=.1)
            elif extra:
                p = probability(z, tp, train[im])
                raw = probability(u, ~tp, train[im])
                risks["u_only"][held[im]] = raw[held[im]]
            risks[key][held[im]] = 1 - p[held[im]]
            cuts = calibrate(q[cal], hit[cal], pos[cal], groups[cal], weights[:, cal], TARGET, True)
            # If even all candidates miss the target, record the recall ceiling
            # and mark the comparison infeasible instead of changing the target.
            feasible = bool(np.isfinite(cuts[0]))
            if not feasible:
                cuts[0] = np.nextafter(0., 1.)
            held_q[held] = q[held]
            alarms[held] = q[held] >= cuts[0]
            counts[key] += boot_counts(q[held], cuts, hit[held], pos[held], weights[:, held])
            details.append(dict(fold=j, calibration_feasible=feasible, threshold=float(cuts[0]),
                                **summary(alarms[held], q[held], cats[held], outcomes[held])))
        policies[key] = dict(summary(alarms, held_q, cats, outcomes), folds=details)
        scores[key + "_score"] = held_q
        scores[key + "_alert"] = alarms
    correlations = {}
    if not single:
        for name, signal in zip(SIGNALS, data[:, 10:13].T):
            risks[name] = signal
        for name in (*SIGNALS, "u_only"):
            signal = risks[name]
            correlations[name] = (float(spearmanr(signal, 1-c).statistic)
                                  if np.ptp(signal) > 0 and np.ptp(c) > 0 else None)
    a, b = matched_pairs(c, cls, tp, fold[im])
    conditional = {}
    for name, keep in (("all", c[a] >= 0), ("smoke", cls[a] == 0), ("fire", cls[a] == 1),
                       ("display", c[a] >= DISPLAY)):
        if keep.any():
            conditional[name] = dict(pairs=int(keep.sum()), **compare(
                risks, a[keep], b[keep], im, weights, () if single else (*CONTRASTS, ("u_only", "B"))))
    table = dict(boxes=len(c), tp=int(tp.sum()), policies=policies,
                 conditional=conditional, spearman_vs_one_minus_confidence=correlations)
    box_rows = pd.DataFrame(dict(image_id=im, fold=fold[im], cls=cls, confidence=c, tp=tp, **risks))
    return table, counts, scores, box_rows


def paired_results(counts, weights, pos):
    denom = np.column_stack((weights[:, ~pos].sum(1), weights[:, pos].sum(1))).astype(float)
    denom[denom == 0] = np.nan
    result = {}
    for new, ref in (*CONTRASTS, ("B", "A"), ("E", "A")):
        if new in counts:
            diff = (counts[new] - counts[ref]) / denom
            result[f"{new}_vs_{ref}"] = dict(fpr_reduction=interval(-diff[:, 0]),
                                             recall_change=interval(diff[:, 1]))
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--single", action="store_true")
    cli.add_argument("--out", type=Path)
    cli.add_argument("--repeats", type=int, default=1000)
    args = cli.parse_args()
    out = args.out or ROOT / "reports/e8b" / ("baseline" if args.single else "validation")
    if (out / "metrics.json").exists() or args.repeats < 1:
        cli.error("Use a new output folder and positive bootstrap count")
    names, cats, groups = validation()
    fold = split_folds(cats, groups)
    paths = [checkpoint(seed) for seed in (SEEDS[:1] if args.single else SEEDS)]
    for path in paths[1:]:
        if not (path.parents[1] / "complete.json").is_file():
            cli.error(f"Wait for training to finish in {path.parents[1]}")
    hashes = [sha256(p) for p in paths]
    if len(set(hashes)) != len(paths):
        cli.error("Duplicate ensemble member")
    cache = RUN / ("single.npz" if args.single else "ensemble.npz")
    if not cache.exists():
        data, stats = extract(paths, names, args.device)
        RUN.mkdir(exist_ok=True, parents=True)
        temp = cache.with_suffix(".tmp.npz")
        np.savez_compressed(temp, names=names, hashes=hashes, stats=json.dumps(stats), **data)
        temp.replace(cache)
    out.mkdir(parents=True, exist_ok=True)
    weights = group_weights(fold, groups, args.repeats, SEED)
    counts = {}
    rows = dict(image=names, fold=fold, group=groups, category=cats)
    with np.load(cache, allow_pickle=False) as file, threadpool_limits(limits=1):
        if list(file["names"]) != names or list(file["hashes"]) != hashes:
            raise ValueError("Stale E8b validation cache")
        report = dict(split="validation", images=len(names), groups=len(set(groups)),
                      target=TARGET, bootstrap=args.repeats, checkpoint_sha256=hashes,
                      timing=json.loads(str(file["stats"])))
        for key in (["A"] if args.single else ["A", "ensemble"]):
            table, paired, predictions, boxes = evaluate(file[key], cats, groups, fold, weights, key == "A")
            report[key] = table
            counts.update(paired)
            rows.update(predictions)
            boxes.to_csv(out / f"{key}_boxes.csv", index=False)
    report["paired"] = paired_results(counts, weights, cats != "background")
    pd.DataFrame(rows).to_csv(out / "alerts.csv", index=False)
    (out / "README.md").write_text(markdown(report), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(out / "metrics.json")


if __name__ == "__main__":
    main()
