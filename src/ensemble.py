"""E8b validation candidates. Fusion is label-free, then TP matching runs once."""
from pathlib import Path
from time import perf_counter

import numpy as np

from src.alert_risk import CANDIDATE, ROOT
from src.box_features import geometry
from src.train_ensemble import SEEDS


def fuse(members):
    """Greedy class-aware clustering, one vote per model per object.

    Input rows are xyxy, confidence, class, log anchor count and log mass.
    A missing vote contributes zero to mean confidence, not to the observed
    score dispersion. Keep missingness separate from localization spread.
    """
    from src.analyze_uncertainty import iou_matrix

    if len(members) not in (1, 3):
        raise ValueError("Expected one or three members")
    rows = np.vstack(members)
    if rows.shape[1] != 8 or not np.isfinite(rows).all():
        raise ValueError("Invalid detections")
    if len(members) == 1:
        return np.column_stack((rows, np.zeros((len(rows), 3))))
    source = np.repeat(np.arange(len(members)), list(map(len, members)))
    busy = np.zeros(len(rows), bool)
    output = []
    for i in np.argsort(-rows[:, 4], kind="stable"):
        if rows[i, 4] < CANDIDATE:
            break
        if busy[i]:
            continue
        peers = np.flatnonzero(~busy & (rows[:, 5] == rows[i, 5]) & (source != source[i]))
        overlaps = iou_matrix(rows[[i], :4], rows[peers, :4])[0]
        ids = [i]
        for m in np.unique(source[peers]):
            idx = np.flatnonzero(source[peers] == m)
            pick = idx[overlaps[idx].argmax()]
            if overlaps[pick] >= .5:
                ids.append(peers[pick])
        busy[ids] = True
        group = rows[ids]
        conf = group[:, 4]
        coords = np.average(group[:, :4], axis=0, weights=conf)
        spread = 0.
        if len(ids) > 1:
            overlap = iou_matrix(group[:, :4], group[:, :4])
            spread = 1 - overlap[np.triu_indices(len(ids), 1)].mean()
        output.append([*coords, conf.sum() / len(members), rows[i, 5],
                       *group[:, 6:8].mean(0), conf.std(), spread, 1 - len(ids)/len(members)])
    return np.asarray(output).reshape(-1, 11)


def load_member(path, seed, device):
    import torch
    import src.edl_model  # noqa: F401

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = ckpt.get("ema") or ckpt["model"]
    args = ckpt["train_args"]
    if (model.names != {0: "smoke", 1: "fire"} or type(model.model[-1]).__name__ != "Detect"
            or args["seed"] != seed or args["imgsz"] != 640
            or Path(model.yaml["yaml_file"]).name != "yolo11n.yaml"):
        raise ValueError(f"Expected standard D-Fire YOLO11n seed {seed} at {path}")
    return model.float().eval().to(device)


def predict(model, x, shape):
    from src.analyze_uncertainty import non_max_suppression

    y = model(x)[0]
    dense = y[0, :6].T.clone().cpu().numpy()
    det = non_max_suppression(y, conf_thres=.001, iou_thres=.7, max_det=300, nc=2)[0].cpu().numpy()
    # A cluster averaging at least .01 must have a leader at or above .01.
    # Keep lower scoring detections too, for the other members' votes.
    geo = geometry(det[:, :4], det[:, 5].astype(int), dense, shape)
    return np.column_stack((det[:, :6], geo[:, 4:]))


def labeled_rows(index, merged, shape, gt):
    from src.analyze_uncertainty import match

    d = merged[merged[:, 4] >= CANDIDATE]
    w, h, left, top = shape
    xy = gt[:, 1:3] * [w, h] + [left, top]
    half = gt[:, 3:5] * [w/2, h/2]
    tp = match(d[:, :4], d[:, 5].astype(int), d[:, 4],
               np.column_stack((xy-half, xy+half)), gt[:, 0].astype(int))
    center = ((d[:, :2] + d[:, 2:4]) / 2 - [left, top]) / [w, h]
    size = np.maximum(d[:, 2:4] - d[:, :2], .01) / [w, h]
    return np.column_stack((np.full(len(d), index), d[:, 5], d[:, 4], tp,
                            center, np.log(size), d[:, 6:]))


def extract(paths, names, device):
    """Batch-one throughput, including preprocessing, NMS, geometry and fusion."""
    import cv2
    import torch
    from src.analyze_uncertainty import letterbox, val_items

    items = {p.name: (p, gt) for p, gt in val_items(ROOT / "data.yaml")}
    if set(names) != set(items):
        raise ValueError("Validation manifest differs from data/val")
    cuda = torch.device(device).type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    if len(paths) not in (1, 3):
        raise ValueError("Expected baseline or complete ensemble")
    models = [load_member(path, seed, device) for seed, path in zip(SEEDS, paths)]
    rows = {"A": []}
    if len(models) == 3:
        rows["ensemble"] = []
    times = {key: [] for key in rows}
    with torch.inference_mode():
        for index, name in enumerate(names):
            path, gt = items[name]
            img = cv2.imread(str(path))
            if img is None:
                raise ValueError(path)
            start = perf_counter()
            rgb, scale, left, top = letterbox(img, 640)
            shape = (img.shape[1]*scale, img.shape[0]*scale, left, top)
            x = torch.from_numpy(rgb[:, :, ::-1].copy()).permute(2, 0, 1)[None].to(device).float()/255
            first = predict(models[0], x, shape)
            single = fuse([first])
            times["A"].append(perf_counter() - start)
            if len(models) == 3:
                merged = fuse([first] + [predict(m, x, shape) for m in models[1:]])
                times["ensemble"].append(perf_counter() - start)
                rows["ensemble"].append(labeled_rows(index, merged, shape, gt))
            rows["A"].append(labeled_rows(index, single, shape, gt))
            if index % 250 == 0:
                print(index, "/", len(names), flush=True)
    stats = dict(device=torch.cuda.get_device_name(device) if cuda else "cpu",
                 peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20 if cuda else None,
                 fps={k: 1/np.mean(v[10:]) for k, v in times.items()})
    return {key: np.vstack(blocks) for key, blocks in rows.items()}, stats
