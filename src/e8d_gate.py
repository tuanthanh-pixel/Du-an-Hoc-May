"""E8d class gates. Raw scores and threshold calibration require no detector."""
import numpy as np
from scipy.special import logit

from src.alert_risk import CANDIDATE, DISPLAY
from src.calibrate_alerts import MARGIN, TARGET, calibrate, quantiles
from src.e8c_data import SIGNALS

CLASSES = ("smoke", "fire")


def class_inputs(boxes, n):
    """Use the best box of EACH class and its neighbors, without ground truth."""
    top = np.zeros((n, 2))
    second = np.zeros_like(top)
    count = np.zeros_like(top)
    u = np.zeros((n, 2, 3))
    c = boxes.confidence.to_numpy()
    signals = boxes[SIGNALS].to_numpy() * [10., 5., 3.]
    for (i, cls), ids in boxes.groupby(["image_id", "cls"], sort=False).indices.items():
        ranked = ids[np.argsort(-c[ids], kind="stable")]
        top[i, cls] = c[ranked[0]]
        u[i, cls] = signals[ranked[0]]
        count[i, cls] = len(ids)
        if len(ids) > 1:
            second[i, cls] = c[ranked[1]]
    context = np.stack((logit(np.clip(top, 1e-8, 1-1e-8)), top >= DISPLAY,
                        np.log1p(100 * second), np.log1p(100 * top[:, ::-1]),
                        np.log1p(count), np.log1p(count[:, ::-1])), axis=2)
    return top, context, np.concatenate((context, u), axis=2)


def class_truth(categories, out):
    present = np.column_stack([np.isin(categories, [name, "both"]) for name in CLASSES])
    # E8 stores best overall, best fire, best smoke.
    hits = out[:, [2, 1]] >= CANDIDATE
    if (hits & ~present).any():
        raise ValueError("Class hit does not match image label")
    return present, hits


def thresholds(scores, present, hits, groups, weights, split):
    """Use only the calibration partition. Each bootstrap draw gets its own cuts."""
    pos, hit = present.any(1), hits.any(1)
    joint = calibrate(scores.max(1), hit, pos, groups, weights, TARGET, True)
    if not split:
        return np.repeat(joint[:, None], 2, axis=1)

    cuts = np.column_stack([
        calibrate(scores[:, k], hits[:, k], present[:, k], groups, weights, TARGET, True)
        for k in range(2)
    ])
    # Prevent easy smoke+fire scenes from dominating smoke-only calibration.
    # Raw smoke-only recall 90% is impossible on some calibration partitions.
    smoke_only = present[:, 0] & ~present[:, 1]
    _, idx, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    smoke_cut = quantiles(scores[:, 0], hits[:, 0] & smoke_only, smoke_only,
                          weights / np.sqrt(sizes[idx]), TARGET)
    feasible = np.isfinite(joint) & np.isfinite(cuts).all(1) & np.isfinite(smoke_cut)
    cuts[:, 0] = np.minimum(cuts[:, 0], smoke_cut)

    # A union of class decisions need not meet the original image-level goal.
    # If it falls short, add the shared gate, never tighten the class thresholds.
    passed = ((scores[None, :, 0] >= cuts[:, 0, None]) |
              (scores[None, :, 1] >= cuts[:, 1, None])) & hit
    raw = (weights * passed).sum(1) >= TARGET * weights[:, pos].sum(1) - 1e-10
    adjusted = weights / np.sqrt(sizes[idx])
    balanced = (adjusted * passed).sum(1) >= (TARGET + MARGIN) * adjusted[:, pos].sum(1) - 1e-10
    fallback = ~(raw & balanced)
    cuts[fallback] = np.minimum(cuts[fallback], joint[fallback, None])
    cuts[~feasible] = np.inf
    return cuts


def held_counts(scores, cuts, present, hits, w):
    """Compute image-level and correctly triggered class outcomes on held groups."""
    yes = scores[None, :, :] >= cuts[:, None, :]
    alerts = yes.any(2)
    smoke_only = present[:, 0] & ~present[:, 1]
    counts = np.column_stack([
        (w * event).sum(1) for event in (
            alerts & ~present.any(1), alerts & hits.any(1),
            yes[:, :, 0] & hits[:, 0] & smoke_only,
            yes[:, :, 0] & hits[:, 0], yes[:, :, 1] & hits[:, 1],
            (yes & hits[None, :, :]).any(2))
    ]).astype(float)
    counts[~np.isfinite(cuts).all(1)] = np.nan
    return counts, yes[0]
