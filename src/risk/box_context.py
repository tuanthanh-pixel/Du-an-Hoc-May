"""Post-NMS context for E7b. Each call sees a single image, without ground truth."""
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from src.risk.alert_risk import CANDIDATE, fit_model, image_features, score
from src.risk.evaluate_boxes import box_inputs


def spatial_context(conf, classes, geometry):
    """Use all candidates, excluding the current box from its own neighborhood.

    Geometry starts with normalized center x/y and log width/height. A competing
    box must have a strictly higher score and the same class. Other-class
    detections provide context but cannot claim the same ground truth.
    """
    c = np.asarray(conf, dtype=float)
    k = np.asarray(classes)
    g = np.asarray(geometry, dtype=float)
    if c.ndim != 1 or c.shape != k.shape or g.ndim != 2 or g.shape[0] != len(c) or g.shape[1] < 4:
        raise ValueError("Expected aligned detections from one image")
    if not (np.all((c > 0) & (c <= 1)) and np.isfinite(g).all() and np.isin(k, [0, 1]).all()):
        raise ValueError("Invalid confidence, geometry or class")
    xy = g[:, :2]
    size = np.exp(g[:, 2:4])
    area = size.prod(axis=1)
    lo, hi = xy - size / 2, xy + size / 2
    overlap = np.minimum(hi[:, None], hi) - np.maximum(lo[:, None], lo)
    inter = np.maximum(overlap, 0).prod(axis=2)
    iou = inter / (area[:, None] + area - inter)
    covered = inter / area[:, None]
    same = (k[:, None] == k) & ~np.eye(len(c), dtype=bool)
    other = k[:, None] != k
    stronger = same & (c[None, :] > c[:, None])

    def peak(x):
        return x.max(axis=1, initial=0.)

    def strength(x):
        return np.log1p(100 * peak(x))

    return np.column_stack((
        strength(c * same), strength(c * other),
        np.log1p(same.sum(1)), np.log1p(other.sum(1)),
        np.log1p(stronger.sum(1)), peak(iou * stronger), peak(covered * stronger),
        strength(iou * c * stronger), strength(covered * c * other),
        strength(iou * c * same * ~stronger),
        np.log1p((stronger & (iou >= .3)).sum(1)),
        np.log1p((same & (iou < .1)).sum(1)),
    ))


def inputs(images, conf, classes, geometry, u, n_images):
    """Generate image and box features without labels. Keep empty images in the index."""
    images = np.asarray(images)
    if (images.ndim != 1 or len(images) != len(conf) or not len(images)
            or (images < 0).any() or (images >= n_images).any()
            or (conf < np.float32(CANDIDATE)).any()):
        raise ValueError("Expected E7 candidates indexed by image")
    order = np.argsort(images, kind="stable")
    cuts = np.flatnonzero(np.diff(images[order])) + 1
    image_x = np.zeros((n_images, len(image_features([], [], []))))
    parts = []
    for idx in np.split(order, cuts):
        image_x[images[idx[0]]] = image_features(conf[idx], classes[idx], u[idx])
        parts.append(spatial_context(conf[idx], classes[idx], geometry[idx]))
    geo = box_inputs(conf, classes, geometry, np.empty((len(conf), 0)))["geometry"]
    box_x = np.column_stack((geo, np.vstack(parts)[np.argsort(order)]))
    return image_x, box_x


def fit(images, image_x, box_x, pos, tp, train, method):
    """Factor P(TP) into P(positive image) and P(TP | positive image)."""
    if method not in ("spatial", "joint", "joint_u"):
        raise ValueError(method)
    use = train[images]
    model = {"method": method, "candidate": CANDIDATE}
    if method != "spatial":
        mode = "context_u" if method == "joint_u" else "context"
        model["image"] = fit_model(image_x, pos, train, mode)
        use = use & pos[images]
    lr = LogisticRegression(C=.1, max_iter=1000).fit(box_x[use], tp[use])
    model.update(coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]))
    return model


def predict(model, images, image_x, box_x):
    if model["candidate"] != CANDIDATE:
        raise ValueError("Unexpected candidate threshold")
    box_probability = expit(box_x @ model["coef"] + model["intercept"])
    if "image" in model:
        box_probability *= score(model["image"], image_x)[images]
    return 1 - box_probability


def predict_one(model, c, classes, geo, u):
    """Score every eligible detection before applying the display threshold."""
    images = np.zeros(len(c), dtype=int)
    image_x, box_x = inputs(images, c, classes, geo, u, 1)
    if model["method"] == "joint_u":
        box_x = np.column_stack((box_x, np.log(u)))
    return predict(model, images, image_x, box_x)
