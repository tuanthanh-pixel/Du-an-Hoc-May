"""Extract E1 validation boxes, pre-NMS support and frozen YOLO features for E7."""
import argparse
from pathlib import Path

import numpy as np

from src.alert_risk import CANDIDATE, ROOT, WEIGHTS

CACHE = ROOT / "runs/e7/boxes.npz"


def geometry(boxes, classes, dense, shape):
    """Normalize dimensions to the original image region and count overlapping anchors."""
    from src.analyze_uncertainty import iou_matrix

    w, h, left, top = shape
    wh = np.maximum(boxes[:, 2:] - boxes[:, :2], .01) / [w, h]
    center = ((boxes[:, 2:] + boxes[:, :2]) / 2 - [left, top]) / [w, h]
    xy, size = dense[:, :2], dense[:, 2:4]
    corners = np.column_stack((xy - size / 2, xy + size / 2))
    iou = iou_matrix(boxes, corners)
    support = np.where(iou >= .5, dense[:, 4:6].T[classes], 0.)
    count = np.log1p((support >= CANDIDATE).sum(axis=1))
    mass = np.log1p(support.sum(axis=1))
    return np.column_stack((center, np.log(wh), count, mass))


def neck_vectors(maps, indices):
    """Preserve scale identity. Each anchor contributes channels from just its own level."""
    widths = [m.shape[0] for m in maps]
    result = np.zeros((len(indices), sum(widths)), dtype=np.float32)
    offset = channel = 0
    for m, width in zip(maps, widths):
        flat = m.flatten(1)
        selected = (indices >= offset) & (indices < offset + flat.shape[1])
        result[selected, channel:channel + width] = flat[:, indices[selected] - offset].T.cpu().numpy()
        channel += width
        offset += flat.shape[1]
    if np.any((indices < 0) | (indices >= offset)):
        raise ValueError("Invalid NMS anchor index")
    return result


def extract(out, device, batch):
    import cv2
    import torch
    from src.analyze_uncertainty import letterbox, load_model, match, non_max_suppression, val_items

    if out.exists():
        raise FileExistsError(out)
    items = val_items(ROOT / "data.yaml")
    model, tag = load_model(WEIGHTS, torch.device(device))
    if tag != "beta" or model.names != {0: "smoke", 1: "fire"}:
        raise ValueError("Expected E1 Beta")
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(items), batch):
            part = items[start:start + batch]
            tensors, meta = [], []
            for path, gt in part:
                img = cv2.imread(str(path))
                if img is None:
                    raise ValueError(path)
                lb, r, left, top = letterbox(img, 640)
                tensors.append(lb[:, :, ::-1])
                meta.append((img.shape[1]*r, img.shape[0]*r, left, top))
            x = torch.from_numpy(np.stack(tensors)).permute(0, 3, 1, 2).contiguous().to(device).float() / 255
            y, preds = model(x)
            dense_batch = y.transpose(1, 2)[:, :, :6].clone()
            dets, indices = non_max_suppression(y, conf_thres=.001, iou_thres=.7,
                                                max_det=300, nc=2, return_idxs=True)
            for i, (_, gt) in enumerate(part):
                keep = dets[i][:, 4] >= CANDIDATE
                if not keep.any():
                    continue
                det = dets[i][keep].cpu().numpy()
                ids = indices[i].flatten()[keep].cpu().numpy()
                dense = dense_batch[i].cpu().numpy()
                cls = det[:, 5].astype(int)
                if not np.allclose(dense[ids, 4 + cls], det[:, 4]):
                    raise ValueError("NMS index alignment failed")
                w, h, left, top = meta[i]
                xy = gt[:, 1:3] * [w, h] + [left, top]
                half = gt[:, 3:5] * [w/2, h/2]
                boxes = np.column_stack((xy - half, xy + half))
                tp = match(det[:, :4], cls, det[:, 4], boxes, gt[:, 0].astype(int))
                geom = geometry(det[:, :4], cls, dense, meta[i])
                neck = neck_vectors([f[i] for f in preds["feats"]], ids)
                u = det[np.arange(len(cls)), 6 + cls]
                chunks.append(np.column_stack((np.full(len(cls), start+i), cls, det[:, 4], u,
                                               tp, geom, neck)).astype(np.float32))
            if start % (batch*25) == 0:
                print(start, "/", len(items), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = np.vstack(chunks)
    np.savez_compressed(out, names=[p.name for p, _ in items], data=data, candidate=CANDIDATE)
    print(out, data.shape)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=CACHE)
    cli.add_argument("--batch", type=int, default=8)
    cli.add_argument("--device", default="cpu")
    args = cli.parse_args()
    extract(args.out.resolve(), args.device, args.batch)
