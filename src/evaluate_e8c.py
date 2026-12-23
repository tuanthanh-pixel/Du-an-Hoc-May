"""E8c: class and confidence specific disagreement, using E8b tables only."""
import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from scipy.special import logit
from threadpoolctl import threadpool_limits

from src.alert_risk import CANDIDATE, DISPLAY, image_features
from src.calibrate_alerts import SEED, TARGET, boot_counts, calibrate, summary
from src.e8c_data import ARCHIVE, ROOT, SIGNALS, audit, load, review, validate
from src.evaluate_boxes import compare, matched_pairs
from src.evaluate_context import maximum
from src.evaluate_ensemble import probability
from src.evaluate_risk import group_weights, interval, partitions
from src.report_e8c import markdown

CONTRASTS = (("H", "F"), ("H", "G"), ("G", "F"), ("H", "D"))


def inputs(boxes, n):
    """Construct predictors without reading the target or earlier fitted scores."""
    im = boxes.image_id.to_numpy()
    cls, c = boxes.cls.to_numpy(), boxes.confidence.to_numpy()
    u = boxes[SIGNALS].to_numpy() * [10., 5., 3.]
    band = 2 * cls + (c >= DISPLAY).astype(int)
    indicators = np.eye(4)[band]
    # All F/G/H models share the same class and confidence band intercepts.
    controls = indicators[:, [1, 3]]
    separate = (indicators[:, :, None] * u[:, None, :]).reshape(len(c), -1)
    image = np.zeros((n, 7))
    top = np.zeros(len(c), bool)
    for i, ids in boxes.groupby("image_id", sort=False).indices.items():
        top[ids[c[ids].argmax()]] = True
        image[i] = image_features(c[ids], cls[ids], np.ones(len(ids)))[:7]
    at_top = np.zeros((n, controls.shape[1] + u.shape[1] + separate.shape[1]))
    at_top[im[top]] = np.column_stack((controls, u, separate))[top]
    ctx = image[:, 1:]
    shared = np.column_stack((ctx, at_top[:, :2]))
    image_x = dict(D=ctx, E=np.column_stack((ctx, at_top[:, 2:5])), F=shared,
                   G=np.column_stack((shared, at_top[:, 2:5])),
                   H=np.column_stack((shared, at_top[:, 5:])))
    z = logit(np.clip(c, 1e-8, 1-1e-8))
    base = np.column_stack((z, cls, cls*z, top, image[im, 1:], controls))
    box_x = dict(F=base, G=np.column_stack((base, u)), H=np.column_stack((base, separate)))
    return image[:, 0] >= CANDIDATE, image_x, box_x


def outcomes(boxes, n):
    im, cls = boxes.image_id.to_numpy(), boxes.cls.to_numpy()
    c, tp = boxes.confidence.to_numpy(), boxes.tp.to_numpy()
    shown = c >= DISPLAY
    return np.column_stack((maximum(im, c*tp, n), maximum(im, c*tp*(cls == 1), n),
                            maximum(im, c*tp*(cls == 0), n), np.bincount(im[shown], minlength=n),
                            np.bincount(im[shown & tp], minlength=n), np.bincount(im, minlength=n)))


def paired(counts, weights, pos):
    denom = np.column_stack((weights[:, ~pos].sum(1), weights[:, pos].sum(1))).astype(float)
    denom[denom == 0] = np.nan
    result = {}
    for key, ref in CONTRASTS:
        delta = (counts[key] - counts[ref]) / denom
        result[f"{key}_vs_{ref}"] = dict(fpr_reduction=interval(-delta[:, 0]),
                                         recall_change=interval(delta[:, 1]))
    return result


def box_metrics(boxes, risks, weights):
    im, cls, c = boxes.image_id.to_numpy(), boxes.cls.to_numpy(), boxes.confidence.to_numpy()
    i, j = matched_pairs(c, cls, boxes.tp.to_numpy(), boxes.fold.to_numpy())
    # Candidate and display boundaries are also confidence-bin boundaries.
    results = {}
    for group, keep in (("all", c[i] > 0), ("smoke", cls[i] == 0), ("fire", cls[i] == 1),
                        ("low", c[i] < DISPLAY), ("display", c[i] >= DISPLAY)):
        if keep.any():
            results[group] = dict(pairs=int(keep.sum()), **compare(
                risks, i[keep], j[keep], im, weights, CONTRASTS[:3]))
    return results


def evaluate(images, boxes, repeats):
    validate(images, boxes)
    cats, groups, fold = (images[k].to_numpy() for k in ("category", "group", "fold"))
    pos = cats != "background"
    im, tp = boxes.image_id.to_numpy(), boxes.tp.to_numpy()
    eligible, image_x, box_x = inputs(boxes, len(images))
    out = outcomes(boxes, len(images))
    hit = out[:, 0] >= CANDIDATE
    weights = group_weights(fold, groups, repeats, SEED)
    scores, risks, counts, policies = {}, {}, {}, {}
    rows = images[["image", "fold", "group", "category", "B_score"]].copy()
    rows["has_tp"] = hit
    for key, x in image_x.items():
        scores[key] = np.zeros(len(images))
        alarms = np.zeros(len(images), dtype=bool)
        counts[key] = np.zeros((len(weights), 2))
        if key in box_x:
            risks[key] = np.zeros(len(boxes))
        details = []
        for j in range(5):
            train, cal, held = partitions(fold, j)
            q = np.where(eligible, probability(x, pos, train & eligible), 0.)
            scores[key][held] = q[held]
            if key in box_x:
                conditional = probability(box_x[key], tp, (train & pos)[im], penalty_c=.1)
                risks[key][held[im]] = (1 - q[im]*conditional)[held[im]]
            cuts = calibrate(q[cal], hit[cal], pos[cal], groups[cal], weights[:, cal], TARGET, True)
            if not np.isfinite(cuts[0]):
                raise ValueError(f"Unattainable calibration recall for fold {j}")
            alarms[held] = q[held] >= cuts[0]
            counts[key] += boot_counts(q[held], cuts, hit[held], pos[held], weights[:, held])
            details.append(dict(fold=j, threshold=float(cuts[0]),
                                **summary(alarms[held], q[held], cats[held], out[held])))
        if key in ("D", "E"):
            if (not np.allclose(scores[key], images[key+"_score"], atol=1e-6, rtol=1e-6)
                    or not np.array_equal(alarms, images[key+"_alert"])):
                raise ValueError(f"E8b {key} was not reproduced. Check the CSVs and package versions.")
        policies[key] = dict(summary(alarms, scores[key], cats, out), folds=details)
        rows[key+"_score"], rows[key+"_alert"] = scores[key], alarms
    queue, flags = review(images, boxes, dict(B=images.B_score.to_numpy(), **scores))
    for name, mask in flags.items():
        rows[name] = mask
    stats = dict(split="validation", images=len(images), groups=int(images.group.nunique()),
                 bootstrap=repeats, seed=SEED, target=TARGET, policies=policies,
                 paired=paired(counts, weights, pos), review=queue,
                 conditional=box_metrics(boxes, risks, weights), audit=audit(images, boxes))
    box_rows = boxes[["image_id", "fold", "cls", "confidence", "tp"]].assign(**risks)
    return stats, rows, box_rows


def save(out, stats, alerts, boxes):
    out.mkdir(parents=True, exist_ok=True)
    temp = out / "E8c_results.tmp"
    contents = {"metrics.json": json.dumps(stats, ensure_ascii=False, indent=2, allow_nan=False),
                "README.md": markdown(stats), "alerts.csv": alerts.to_csv(index=False),
                "boxes.csv": boxes.to_csv(index=False)}
    with ZipFile(temp, "w", ZIP_DEFLATED) as z:
        for name, body in contents.items():
            z.writestr(name, body.encode("utf-8"))
    with ZipFile(temp) as z:
        if z.testzip() is not None:
            raise ValueError("Corrupt output archive")
    dest = out / "E8c_results.zip"
    temp.replace(dest)
    return dest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=ARCHIVE)
    cli.add_argument("--out", type=Path, default=ROOT / "runs/e8c")
    cli.add_argument("--audit", action="store_true", help="Inspect saved scores only, without fitting")
    args = cli.parse_args()
    path = args.input
    if path == ARCHIVE and not path.exists():
        path = ROOT / ARCHIVE.name
        if not path.is_file():
            path = ROOT / "reports/e8b/validation"
    images, boxes, source = load(path)
    if args.audit:
        print(json.dumps(audit(images, boxes), indent=2))
        return
    if (args.out / "E8c_results.zip").exists():
        cli.error("Choose a fresh --out directory to preserve the previous archive")
    print("Checking E8b controls and evaluating E8c on validation...", flush=True)
    with threadpool_limits(limits=1):
        stats, alerts, box_rows = evaluate(images, boxes, 1000)
    stats["source"] = source
    print("Return this file:", save(args.out, stats, alerts, box_rows))


if __name__ == "__main__":
    main()
