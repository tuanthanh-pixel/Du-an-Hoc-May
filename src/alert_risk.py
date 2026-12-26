"""E8 image-level alert with E7b box risk. Demo: python -m src.alert_risk --image PATH"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "runs/proposed/yolo11n_edl_beta/weights/best.pt"
CANDIDATE = 0.01
DISPLAY = 0.25
TARGETS = (0.8, 0.9)
FEATURES = ("logit_top", "class", "interaction", "same", "other", "count", "log_u")
METHODS = {"confidence": (), "class": FEATURES[:3], "context": FEATURES[:6],
           "context_u": FEATURES}


def image_features(conf, classes, uncertainty):
    """Extract features before reading any labels. NMS and ranking stay unchanged."""
    c, k, u = map(np.asarray, (conf, classes, uncertainty))
    if not (c.ndim == 1 and c.shape == k.shape == u.shape):
        raise ValueError("Expected aligned detection vectors")
    if not len(c):
        return np.zeros(1 + len(FEATURES))
    if not (np.all((c > 0) & (c <= 1)) and np.all((u > 0) & (u <= 1))
            and np.isin(k, [0, 1]).all()):
        raise ValueError("Invalid E1 confidence, class or Beta uncertainty")
    i = c.argmax()
    z = logit(np.clip(c[i], 1e-8, 1 - 1e-8))
    same = (k == k[i])
    same[i] = False
    return np.array([c[i], z, k[i], k[i] * z, np.log1p(100 * c[same].max(initial=0)),
                     np.log1p(100 * c[k != k[i]].max(initial=0)),
                     np.log1p((c >= .01).sum()), np.log(u[i])])


def fit_model(x, positive, train, method):
    """Fit P(photo has smoke or fire | candidate). Serialize numbers only."""
    cols = METHODS[method]
    model = {"method": method, "features": list(cols), "candidate": CANDIDATE}
    if cols:
        use = train & (x[:, 0] >= CANDIDATE)
        if np.unique(positive[use]).size != 2:
            raise ValueError("Both candidate classes are required for fitting")
        lr = LogisticRegression(C=1, max_iter=500).fit(x[use, 1:1 + len(cols)], positive[use])
        model.update(coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]))
    return model


def score(model, x):
    if model["features"] != list(METHODS[model["method"]]) or model["candidate"] != CANDIDATE:
        raise ValueError("Risk model and feature extraction do not match")
    q = x[:, 0]
    if model["features"]:
        q = expit(x[:, 1:1 + len(model["coef"])] @ model["coef"] + model["intercept"])
    return np.where(x[:, 0] >= CANDIDATE, q, 0.)


def decide(model, conf, classes, uncertainty, target):
    """Return box indices, keeping the original YOLO scores for display."""
    x = image_features(conf, classes, uncertainty)
    if x[0] < CANDIDATE:
        return {"decision": "no_candidate", "background_risk": None, "display_indices": []}
    threshold = model["thresholds"][str(target)]
    if threshold is None:
        raise ValueError("Recall target infeasible on calibration data")
    q = float(score(model, x[None, :])[0])
    return {"decision": "alert" if q >= threshold else "review",
            "background_risk": 1 - q, "display_indices": np.flatnonzero(np.asarray(conf) >= DISPLAY).tolist()}


def predict_image(path, model, target, weights=WEIGHTS, device="cpu", box_model=None):
    import cv2

    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Unreadable image: {path}")
    net = load_detector(weights, device)
    return predict_frame(img, net, model, target, device, box_model)


def load_detector(weights=WEIGHTS, device="cpu"):
    import torch
    from src.analyze_uncertainty import load_model

    net, variant = load_model(weights, torch.device(device))
    if variant != "beta" or net.names != {0: "smoke", 1: "fire"}:
        raise ValueError("Expected E1 Beta with 0=smoke, 1=fire")
    return net


def predict_frame(img, net, model, target, device="cpu", box_model=None):
    """Use the same E8 decision and E7b display logic on a BGR frame."""
    import torch
    from src.analyze_uncertainty import letterbox, non_max_suppression

    rgb, scale, left, top = letterbox(img, 640)
    x = torch.from_numpy(rgb[:, :, ::-1].copy()).permute(2, 0, 1)[None].to(device).float() / 255
    with torch.inference_mode():
        y, preds = net(x)
        dense = y[0, :6].T.clone().cpu().numpy()
        boxes, indices = non_max_suppression(y, conf_thres=.001, iou_thres=.7, max_det=300,
                                             nc=2, return_idxs=True)
        det = boxes[0].cpu().numpy()
    classes = det[:, 5].astype(int)
    u = det[np.arange(len(det)), 6 + classes]
    result = decide(model, det[:, 4], classes, u, target)
    shown = result.pop("display_indices")
    h, w = img.shape[:2]
    if shown and box_model is not None:
        from src.risk.box_features import geometry, neck_vectors
        from src.risk.evaluate_boxes import box_inputs

        if box_model["candidate"] != CANDIDATE:
            raise ValueError("Box model and candidate threshold do not match")
        shape = (w*scale, h*scale, left, top)
        if box_model["method"] == "neck":
            geo = geometry(det[shown, :4], classes[shown], dense, shape)
            ids = indices[0].flatten().cpu().numpy()[shown]
            neck = neck_vectors([f[0] for f in preds["feats"]], ids)
            features = box_inputs(det[shown, 4], classes[shown], geo, neck)["neck"]
            error = expit(features @ box_model["coef"] + box_model["intercept"])
        elif box_model["method"] == "joint_u":
            from src.risk.box_context import predict_one

            # Lower-scoring neighbors are still informative for the displayed boxes.
            keep = det[:, 4] >= CANDIDATE
            geo = geometry(det[keep, :4], classes[keep], dense, shape)
            risk = predict_one(box_model, det[keep, 4], classes[keep], geo, u[keep])
            error = risk[det[keep, 4] >= DISPLAY]
        else:
            raise ValueError("Unknown box risk model")
    boxes = []
    for j, i in enumerate(shown):
        xy = (det[i, :4] - [left, top, left, top]) / scale
        boxes.append({"class": net.names[classes[i]], "confidence": float(det[i, 4]),
                      "fp_risk": float(error[j]) if box_model is not None else None,
                      "beta_u": float(u[i]),
                      "xyxy": xy.clip(0, [w, h, w, h]).tolist()})
    return {**result, "boxes": boxes, "policy": model.get("policy", "e6"),
            "target_recall": target, "alert_score_threshold": model["thresholds"][str(target)],
            "alert_without_visible_box": result["decision"] == "alert" and not boxes}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--image", type=Path, required=True)
    cli.add_argument("--model", type=Path, default=ROOT / "reports/e8/demo.json")
    cli.add_argument("--box-model", type=Path, default=ROOT / "reports/e7b/demo.json")
    cli.add_argument("--target", type=float, choices=TARGETS, default=.9)
    cli.add_argument("--device", default="cpu")
    args = cli.parse_args()
    print(json.dumps(predict_image(args.image.resolve(), json.loads(args.model.read_text(encoding="utf-8")),
                                   args.target, device=args.device,
                                   box_model=json.loads(args.box_model.read_text(encoding="utf-8"))), indent=2))
