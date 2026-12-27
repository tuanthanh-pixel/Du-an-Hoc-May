"""Shared image preprocessing, checkpoint loading and box geometry for YOLO."""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import torch

from src.paths import RUNS

os.environ.setdefault("YOLO_CONFIG_DIR", str(RUNS / ".ultralytics"))

import src.edl_model  # noqa: E402,F401  (checkpoint classes)
from ultralytics.utils.nms import non_max_suppression  # noqa: E402


def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, float, float]:
    h, w = img.shape[:2]
    r = size / max(h, w)
    nh, nw = round(h * r), round(w * r)
    out = np.full((size, size, 3), 114, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, left, top


def load_model(weights: Path, device: torch.device):
    """Load a trusted local checkpoint and identify its evidence head."""
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    model = (ckpt.get("ema") or ckpt["model"]).float().eval().to(device)
    head = model.model[-1]
    if getattr(head, "reg_max", 1) <= 1:
        raise SystemExit(f"{weights}: mô hình không có DFL, không đo được dfl_entropy.")
    return model, {"EDLDetect": "dirichlet", "BetaEDLDetect": "beta"}.get(type(head).__name__)


def filter_detections(predictions, *, nc: int):
    """Keep anchor indices and the evidence channels after class-wise NMS."""
    return non_max_suppression(
        predictions, conf_thres=0.001, iou_thres=0.7, max_det=300, nc=nc, return_idxs=True
    )


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], axis=1)  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)
