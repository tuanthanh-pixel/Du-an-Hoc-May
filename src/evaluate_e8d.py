"""Compare class-specific alerts on cached validation data. No YOLO inference."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.alert_risk import DISPLAY
from src.calibrate_alerts import SEED, TARGET, summary
from src.e8c_data import ARCHIVE, ROOT, load
from src.e8d_gate import CLASSES, class_inputs, class_truth, held_counts, thresholds
from src.evaluate_e8c import inputs, outcomes
from src.evaluate_ensemble import probability
from src.evaluate_risk import group_weights, interval, partitions

E8C = ROOT / "runs/e8c/E8c_results.zip"
MEASURES = ("fpr", "recall", "smoke_only_trigger", "smoke_trigger", "fire_trigger", "matched_recall")
PAIRS = (("L", "K"), ("L", "J"), ("K", "I"), ("J", "I"), ("L", "H"), ("B_split", "B"))


def read_reference(path, images, provenance, hit):
    """Read the old H decisions only for auditing, never as fitted predictors."""
    with ZipFile(path) as archive:
        meta = json.loads(archive.read("metrics.json"))
        ref = pd.read_csv(io.BytesIO(archive.read("alerts.csv")), float_precision="round_trip")
    if (meta["split"] != "validation" or meta["source"]["checkpoint_sha256"] != provenance["checkpoint_sha256"]
            or not ref[["image", "fold", "group", "category"]].equals(
                images[["image", "fold", "group", "category"]])
            or not np.array_equal(ref.has_tp, hit)
            or not np.allclose(ref.B_score, images.B_score, rtol=0, atol=1e-10)
            or not np.array_equal(ref.D_alert, images.D_alert)
            or not np.array_equal(ref.E_alert, images.E_alert)):
        raise ValueError("E8c image order, groups, labels or checkpoints differ from E8b")
    cuts = np.array([f["threshold"] for f in meta["policies"]["H"]["folds"]])
    if not np.array_equal(ref.H_score >= cuts[ref.fold], ref.H_alert):
        raise ValueError("Invalid H decisions")
    return ref


def blocked_cases(ref, boxes, out):
    first = boxes.loc[boxes.groupby("image_id").confidence.idxmax()].set_index("image_id")
    blocked = ref.has_tp & ~ref.H_alert
    rows = ref.loc[blocked, ["image", "fold", "group", "category", "H_score"]].copy()
    rows["best_tp"] = out[blocked, 0]
    rows["visible_tp"] = rows.best_tp >= DISPLAY
    for k in ("cls", "confidence", "tp"):
        rows["top_" + k] = first.loc[rows.index, k]
    return rows


def fold_scores(top, designs, hits, pos, train, h_features=None):
    scores = {"B": top}
    if h_features is not None:
        eligible = top.max(1) > 0
        q = np.where(eligible, probability(h_features, pos, train & eligible), 0.)
        # H is an image gate. Only its image-level comparisons are meaningful.
        scores["H"] = np.repeat(q[:, None], 2, axis=1)
        for key, x in zip(("I", "J"), designs):
            values = np.zeros_like(top)
            for k in range(2):
                use = top[:, k] > 0
                values[use, k] = probability(x[:, k], hits[:, k], train & use)[use]
            scores[key] = values
    return scores


def compare(counts, weights, present):
    pos = present.any(1)
    masks = (~pos, pos, present[:, 0] & ~present[:, 1], present[:, 0], present[:, 1], pos)
    denom = np.column_stack([weights[:, mask].sum(1) for mask in masks]).astype(float)
    denom[denom == 0] = np.nan
    table = {}
    for new, old in PAIRS:
        if new not in counts:
            continue
        diff = (counts[new] - counts[old]) / denom
        diff[:, 0] *= -1
        labels = ("fpr_reduction", *MEASURES[1:])
        table[new + "_vs_" + old] = {
            name: interval(diff[:, i]) for i, name in enumerate(labels) if old != "H" or i < 2}
    return table


def evaluate(images, boxes, ref, repeats=1000, audit=False):
    cats, groups, fold = (images[k].to_numpy() for k in ("category", "group", "fold"))
    out = outcomes(boxes, len(images))
    present, hits = class_truth(cats, out)
    top, context, uncertainty = class_inputs(boxes, len(images))
    h_features = None if audit else inputs(boxes, len(images))[1]["H"]
    weights = group_weights(fold, groups, repeats, SEED)
    plans = {"B": ("B", False), "B_split": ("B", True)}
    if not audit:
        plans.update(H=("H", False), I=("I", False), J=("J", False), K=("I", True), L=("J", True))
    counts = {k: np.zeros((len(weights), len(MEASURES))) for k in plans}
    gates = {k: np.zeros_like(hits) for k in plans}
    details = {k: [] for k in plans}
    rows = ref[["image", "group", "fold", "category", "has_tp", "H_alert"]].copy()
    rows["smoke_tp"], rows["fire_tp"] = hits.T
    for j in range(5):
        train, cal, held = partitions(fold, j)
        scores = fold_scores(top, (context, uncertainty), hits, present.any(1), train, h_features)
        for source, q in scores.items():
            for k, name in enumerate(CLASSES):
                if source != "H":
                    rows.loc[held, source+"_"+name+"_score"] = q[held, k]
        for key, (source, split) in plans.items():
            q = scores[source]
            cuts = thresholds(q[cal], present[cal], hits[cal], groups[cal], weights[:, cal], split)
            if not np.isfinite(cuts[0]).all():
                raise ValueError(f"Recall constraints infeasible on calibration fold {j} for {key}")
            numbers, decisions = held_counts(q[held], cuts, present[held], hits[held], weights[:, held])
            counts[key] += numbers
            gates[key][held] = decisions
            details[key].append(dict(fold=j, thresholds=cuts[0].tolist(),
                                     valid=int(np.isfinite(cuts[1:]).all(1).sum()),
                                     **summary(decisions.any(1), q[held].max(1), cats[held], out[held])))
            if key in ("B", "H"):
                reference = images if key == "B" else ref
                if (not np.array_equal(decisions.any(1), reference.loc[held, key+"_alert"])
                        or not np.allclose(q[held].max(1), reference.loc[held, key+"_score"], atol=1e-6)):
                    raise ValueError(f"Could not reproduce {key}. Check input files and dependencies.")
    policies = {}
    eligible = top.max(1)
    for key, yes in gates.items():
        alerts = yes.any(1)
        rows[key+"_alert"] = alerts
        policy = dict(summary(alerts, eligible, cats, out), folds=details[key])
        if key != "H":
            rows[key+"_smoke"], rows[key+"_fire"] = yes.T
            matched = (yes & hits).any(1)
            policy.update(matched_recall=float(matched[present.any(1)].mean()),
                          smoke_trigger=float((yes[:, 0] & hits[:, 0]).sum() / present[:, 0].sum()),
                          fire_trigger=float((yes[:, 1] & hits[:, 1]).sum() / present[:, 1].sum()),
                          smoke_only_trigger=float((yes[:, 0] & hits[:, 0])[cats == "smoke"].mean()),
                          wrong_class_only=int((alerts & hits.any(1) & ~matched).sum()),
                          rescued_from_H=int((~ref.H_alert & matched).sum()),
                          lost_from_H=int((ref.H_alert & hits.any(1) & ~matched).sum()))
        policies[key] = policy
    stats = dict(split="validation", images=len(ref), groups=len(set(groups)), bootstrap=repeats,
                 seed=SEED, target=TARGET, policies=policies, paired=compare(counts, weights, present))
    return stats, rows, blocked_cases(ref, boxes, out)


def locate(path):
    if path.is_file():
        return path
    for folder in (ROOT / "runs", ROOT):
        if (folder / path.name).is_file():
            return folder / path.name
    if path == ARCHIVE and (ROOT / "reports/e8b/validation/metrics.json").is_file():
        return ROOT / "reports/e8b/validation"
    raise FileNotFoundError(f"Missing {path.name}. Use --e8b and --e8c to specify both ZIPs.")


def main():
    from src.report_e8d import save
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--e8b", type=Path, default=ARCHIVE)
    cli.add_argument("--e8c", type=Path, default=E8C)
    cli.add_argument("--out", type=Path, default=ROOT / "runs/e8d")
    cli.add_argument("--audit", action="store_true", help="Only count errors and calibrate raw confidence")
    args = cli.parse_args()
    if (args.out / ("E8d_audit.zip" if args.audit else "E8d_results.zip")).exists():
        cli.error("Use a new --out directory to keep your existing results")
    e8b, e8c = locate(args.e8b), locate(args.e8c)
    images, boxes, provenance = load(e8b)
    ref = read_reference(e8c, images, provenance, outcomes(boxes, len(images))[:, 0] > 0)
    print(f"Validated {len(images)} images and {len(boxes)} boxes. Evaluating gates...", flush=True)
    with threadpool_limits(limits=1):
        stats, rows, blocked = evaluate(images, boxes, ref, 0 if args.audit else 1000, audit=args.audit)
    stats["source"] = dict(provenance, e8c_sha256=hashlib.sha256(e8c.read_bytes()).hexdigest())
    print(save(args.out, stats, rows, blocked, args.audit))


if __name__ == "__main__":
    main()
