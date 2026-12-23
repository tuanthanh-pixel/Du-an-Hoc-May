"""Read only validation tables from E8b. No inference, training or checkpoint loading."""
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "runs/e8b/E8b_results.zip"
SIGNALS = ["score_std", "iou_spread", "missing"]
FILES = ("alerts.csv", "ensemble_boxes.csv", "metrics.json")


def load(path):
    if path.is_dir():
        raw = {f: (path / f).read_bytes() for f in FILES}
    else:
        with ZipFile(path) as z:
            raw = {f: z.read("reports/e8b/validation/" + f) for f in FILES}
    meta = json.loads(raw["metrics.json"])
    if meta["split"] != "validation" or len(set(meta["checkpoint_sha256"])) != 3:
        raise ValueError("Expected E8b validation with three distinct checkpoints")
    images, boxes = [pd.read_csv(io.BytesIO(raw[f]), float_precision="round_trip") for f in FILES[:2]]
    manifest = json.loads((ROOT / "reports/eda/validation_split.json").read_text(encoding="utf-8"))
    if (list(images.image) != sorted(manifest["validation_images"])
            or len(images) != meta["images"] or images.group.nunique() != meta["groups"]
            or len(boxes) != meta["ensemble"]["boxes"] or boxes.tp.sum() != meta["ensemble"]["tp"]):
        raise ValueError("Tables do not match E8b or the validation manifest")
    validate(images, boxes)
    provenance = dict(checkpoint_sha256=meta["checkpoint_sha256"],
                      input_sha256={k: hashlib.sha256(v).hexdigest() for k, v in raw.items()})
    return images, boxes, provenance


def validate(images, boxes):
    if (images.image.duplicated().any() or images.group.isna().any()
            or set(images.fold) != set(range(5)) or images.groupby("group").fold.nunique().max() != 1
            or not images.category.isin(["background", "smoke", "fire", "both"]).all()):
        raise ValueError("Invalid folds, pHash groups or image labels")
    idx = boxes.image_id.to_numpy()
    if (idx.dtype.kind not in "iu" or not boxes.image_id.between(0, len(images)-1).all()
            or not np.array_equal(images.fold.to_numpy()[idx], boxes.fold)
            or not boxes.cls.isin([0, 1]).all() or boxes.tp.dtype != bool
            or not boxes.confidence.between(.01, 1).all()
            or not all(boxes[k].between(0, 1).all() for k in SIGNALS)
            or images.D_alert.dtype != bool):
        raise ValueError("Invalid or misaligned E8b detections")
    if np.any(boxes.tp & (images.category.to_numpy()[idx] == "background")):
        raise ValueError("TP on a background image")
    top = boxes.groupby("image_id").confidence.max().reindex(images.index, fill_value=0)
    if not np.allclose(top, images.B_score, atol=1e-10, rtol=0):
        raise ValueError("Image and box confidence disagree")


def review_mask(pool, scores, fold):
    """Prioritize 10% of D's non-alert candidates in each fold, without labels."""
    chosen = np.zeros(len(pool), bool)
    for j in range(5):
        ids = np.flatnonzero(pool & (fold == j))
        budget = int(np.ceil(len(ids) * .10))
        chosen[ids[np.argsort(-scores[ids], kind="stable")[:budget]]] = True
    return chosen


def review(images, boxes, scores):
    """Count true detections found for inspection, never credit them as actual alerts."""
    hit = np.zeros(len(images), bool)
    hit[boxes.image_id[boxes.tp]] = True
    pool = (~images.D_alert & (images.B_score > 0)).to_numpy()
    background = images.category.to_numpy() == "background"
    result = dict(pool=int(pool.sum()), missed_with_tp=int((pool & hit).sum()), methods={})
    flags = {}
    for key, q in scores.items():
        chosen = review_mask(pool, q, images.fold.to_numpy())
        flags[key + "_review"] = chosen
        result["methods"][key] = dict(checked=int(chosen.sum()), with_tp=int((chosen & hit).sum()),
                                      background=int((chosen & background).sum()),
                                      positive_without_tp=int((chosen & ~background & ~hit).sum()))
    return result, flags


def audit(images, boxes):
    stats, _ = review(images, boxes, {k: images[k + "_score"].to_numpy() for k in "BDE"})
    idx = boxes.groupby("image_id").confidence.idxmax()
    top = boxes.loc[idx]
    groups = {}
    for label, cls in (("smoke", 0), ("fire", 1)):
        for band, high in (("low", False), ("high", True)):
            ids = top.loc[(top.cls == cls) & ((top.confidence >= .25) == high), "image_id"]
            sub = images.loc[ids]
            bg = sub.category == "background"
            groups[f"{label}_{band}"] = dict(images=len(ids), background=int(bg.sum()),
                                              D_false=int((bg & sub.D_alert).sum()),
                                              E_false=int((bg & sub.E_alert).sum()))
    return dict(review=stats, by_top_box=groups)
