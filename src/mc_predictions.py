"""E8e anchor-aligned Monte Carlo predictions on D-Fire validation only."""
from time import perf_counter

import cv2
import numpy as np
import torch
from ultralytics.utils.metrics import _match_iou, ap_per_class

from src.alert_risk import CANDIDATE, ROOT
from src.analyze_uncertainty import iou_matrix, letterbox, non_max_suppression, val_items
from src.box_features import geometry
from src.ensemble import labeled_rows, load_member
from src.mc_dropout import SAMPLES, sample_head, switches


def disagreement(draws, classes):
    """Per selected anchor: score std, mean IoU loss to center box, weak/class-flipped vote rate."""
    if len(draws) == 1:
        return np.zeros((len(classes), 3))
    scores = draws[:, np.arange(len(classes)), 4 + classes]
    weak = (scores < CANDIDATE) | (draws[:, :, 4:6].argmax(axis=2) != classes)
    center, size = draws[:, :, :2], draws[:, :, 2:4]
    lo, hi = center - size/2, center + size/2
    inter = np.maximum(np.minimum(hi, hi.mean(0)) - np.maximum(lo, lo.mean(0)), 0).prod(2)
    union = size.prod(2) + size.mean(0).prod(1) - inter
    spread = 1 - np.clip(inter / np.maximum(union, 1e-9), 0, 1).mean(0)
    return np.column_stack((scores.std(0), spread, weak.mean(0)))


def candidates(draws, shape):
    """Average xywh and class probabilities before NMS. Never associate boxes by row after NMS."""
    mean = draws.mean(0, keepdim=True)
    dense = mean[0].T.contiguous().cpu().numpy()
    outputs, indices = non_max_suppression(mean.clone(), conf_thres=.001, iou_thres=.7,
                                           max_det=300, nc=2, return_idxs=True)
    det = outputs[0].cpu().numpy()
    keep = det[:, 4] >= CANDIDATE
    if not keep.any():
        return np.empty((0, 11)), det
    d = det[keep]
    cls = d[:, 5].astype(int)
    ids = indices[0].flatten()[outputs[0][:, 4] >= CANDIDATE]
    selected = draws.index_select(2, ids.long()).transpose(1, 2).cpu().numpy()
    if not np.allclose(selected.mean(0)[np.arange(len(d)), 4+cls], d[:, 4], atol=1e-6):
        raise ValueError("NMS selected a different anchor than the stochastic samples")
    geo = geometry(d[:, :4], cls, dense, shape)
    return np.column_stack((d[:, :6], geo[:, 4:], disagreement(selected, cls))), det


def ap_rows(det, gt, shape):
    w, h, left, top = shape
    xy = gt[:, 1:3] * [w, h] + [left, top]
    half = gt[:, 3:5] * [w/2, h/2]
    iou = iou_matrix(np.column_stack((xy-half, xy+half)), det[:, :4])
    iou *= gt[:, 0, None] == det[None, :, 5]
    return _match_iou(iou, np.linspace(.5, .95, 10)), det[:, 4], det[:, 5], gt[:, 0]


@torch.inference_mode()
def collect(baseline, best, names, device):
    torch.manual_seed(3407)
    items = {p.name: (p, gt) for p, gt in val_items(ROOT / "data.yaml")}
    if set(items) != set(names):
        raise ValueError("Validation images differ from the manifest")
    original = load_member(baseline, 3407, device)
    model = load_member(best, 3407, device)
    head = model.model[-1]
    switches(head)
    keys = ("baseline", "off", *(f"mc{n}" for n in SAMPLES))
    rows = {k: [] for k in keys}
    ap = {k: [] for k in keys}
    seconds = dict.fromkeys(keys, 0.)
    varied = False
    for index, name in enumerate(names):
        path, gt = items[name]
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(path)
        start = perf_counter()
        rgb, r, left, top = letterbox(image, 640)
        shape = (image.shape[1]*r, image.shape[0]*r, left, top)
        x = torch.from_numpy(rgb[:, :, ::-1].copy()).permute(2, 0, 1)[None].to(device).float()/255
        torch.cuda.synchronize(device)
        prep = perf_counter() - start

        def record(key, draws, elapsed):
            tick = perf_counter()
            merged, det = candidates(draws, shape)
            if index >= 10:
                seconds[key] += prep + elapsed + perf_counter() - tick
            rows[key].append(labeled_rows(index, merged, shape, gt))
            ap[key].append(ap_rows(det, gt, shape))

        tick = perf_counter()
        base = original(x)[0]
        torch.cuda.synchronize(device)
        record("baseline", base, perf_counter()-tick)
        tick = perf_counter()
        deterministic, raw = model(x)
        torch.cuda.synchronize(device)
        elapsed = perf_counter()-tick
        record("off", deterministic, elapsed)
        parts = []
        for n in SAMPLES:
            tick = perf_counter()
            parts.append(sample_head(head, raw["feats"], n - sum(len(p) for p in parts)))
            torch.cuda.synchronize(device)
            elapsed += perf_counter()-tick
            draws = torch.cat(parts)
            record(f"mc{n}", draws, elapsed)
        if index < 10:
            varied |= not torch.equal(draws[0], draws[1])
        if index == 9 and not varied:
            raise RuntimeError("Identical Monte Carlo draws, check dropout")
        if index % 250 == 0:
            print(f"Validation {index}/{len(names)}", flush=True)
    stats = {}
    for key in keys:
        arrays = [np.concatenate(col) for col in zip(*ap[key])]
        values = ap_per_class(*arrays)[5]
        stats[key] = dict(map50=float(values[:, 0].mean()), map50_95=float(values.mean()),
                          fps=(len(names)-10)/seconds[key])
    return {k: np.vstack(v) for k, v in rows.items()}, stats
