"""Bước E0: độ bất định có thêm thông tin ngoài confidence không? Chỉ dùng tập VALIDATION.

    python src/analyze_uncertainty.py
    python src/analyze_uncertainty.py --baseline runs/baseline/baseline_yolo11n_ket_qua/best.pt --out runs/e1_recheck

Với mỗi checkpoint, chạy validation một lần, ghép detection với ground truth (IoU >= 0,5, cùng lớp) và đo:
  1. Tương quan của từng điểm bất định với 1 - confidence.
  2. AUROC phân biệt detection sai (FP) với đúng (TP), toàn bộ và trong từng khoảng confidence.
     AUROC trong khoảng confidence gần 0,5 nghĩa là điểm đó không thêm thông tin ngoài confidence.
  3. Báo động giả mức ảnh: chọn ngưỡng trên một nửa validation để đạt recall mục tiêu, đo trên nửa còn lại
     (đổi vai rồi lấy trung bình). So bộ lọc chỉ confidence với bộ lọc kép confidence + bất định.

Điểm bất định:
  - vacuity  : K / sum(alpha), chỉ có ở mô hình EDL Dirichlet
  - beta_u, beta_1-p: độ bất định 2/(alpha+beta) và 1 - p của lớp dự đoán, chỉ có ở mô hình EDL Beta (E1)
  - dfl_entropy: entropy chuẩn hóa của phân phối DFL 4 cạnh hộp, có ở mọi YOLO11 (độ bất định vị trí)
Không đọc tập test.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs" / ".ultralytics"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

import src.edl_model  # noqa: E402,F401  (cần để đọc checkpoint EDL)
from src.paths import baseline_checkpoint, beta_checkpoint  # noqa: E402
from ultralytics.utils.nms import non_max_suppression  # noqa: E402

SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CONF_BINS = 10
TARGETS = (0.80, 0.90)


# ---------------------------------------------------------------- dữ liệu
def val_items(data_yaml: Path) -> list[tuple[Path, np.ndarray]]:
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    base = Path(cfg.get("path") or data_yaml.parent)
    if not base.is_absolute():
        base = (data_yaml.parent / base).resolve()
    img_dir = base / cfg["val"]
    lab_dir = img_dir.parent / "labels"
    items = []
    for img in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in SUFFIXES):
        lab = lab_dir / f"{img.stem}.txt"
        rows = [r.split() for r in lab.read_text(encoding="utf-8").splitlines() if r.strip()] if lab.is_file() else []
        items.append((img, np.array([[float(v) for v in r[:5]] for r in rows], dtype=np.float32).reshape(-1, 5)))
    return items


def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, float, float]:
    h, w = img.shape[:2]
    r = size / max(h, w)
    nh, nw = round(h * r), round(w * r)
    out = np.full((size, size, 3), 114, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, left, top


# ---------------------------------------------------------------- mô hình
def load_model(weights: Path, device: torch.device):
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    model = (ckpt.get("ema") or ckpt["model"]).float().eval().to(device)
    head = model.model[-1]
    if getattr(head, "reg_max", 1) <= 1:
        raise SystemExit(f"{weights}: mô hình không có DFL, không đo được dfl_entropy.")
    return model, {"EDLDetect": "dirichlet", "BetaEDLDetect": "beta"}.get(type(head).__name__)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], axis=1)  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match(det_xyxy, det_cls, det_conf, gt_xyxy, gt_cls) -> np.ndarray:
    tp = np.zeros(len(det_conf), dtype=bool)
    if len(gt_cls) == 0 or len(det_conf) == 0:
        return tp
    ious = iou_matrix(det_xyxy, gt_xyxy)
    used = np.zeros(len(gt_cls), dtype=bool)
    for i in np.argsort(-det_conf):
        cand = np.where((gt_cls == det_cls[i]) & ~used & (ious[i] >= 0.5))[0]
        if len(cand):
            j = cand[np.argmax(ious[i, cand])]
            used[j] = tp[i] = True
    return tp


@torch.no_grad()
def collect(weights: Path, items, imgsz: int, device: torch.device, batch: int) -> dict[str, np.ndarray]:
    model, is_edl = load_model(weights, device)
    nc = len(model.names)
    out = {k: [] for k in ("img", "conf", "cls", "tp", "vacuity", "beta_u", "beta_1-p", "dfl_entropy")}
    for start in range(0, len(items), batch):
        chunk = items[start:start + batch]
        tensors, metas = [], []
        for path, _ in chunk:
            img = cv2.imread(str(path))
            if img is None:
                raise SystemExit(f"Không đọc được ảnh: {path}")
            lb, r, left, top = letterbox(img, imgsz)
            tensors.append(torch.from_numpy(lb[..., ::-1].copy()).permute(2, 0, 1))
            metas.append((img.shape[1], img.shape[0], r, left, top))
        x = torch.stack(tensors).to(device).float() / 255
        y, preds = model(x)
        dets, keep = non_max_suppression(y, conf_thres=0.001, iou_thres=0.7, max_det=300, nc=nc, return_idxs=True)
        b, _, a = preds["boxes"].shape
        dist = preds["boxes"].float().view(b, 4, -1, a).softmax(2)
        entropy = (-(dist * dist.clamp_min(1e-12).log()).sum(2) / math.log(dist.shape[2])).mean(1)  # (B, A)
        for k, ((path, gt), (w, h, r, left, top)) in enumerate(zip(chunk, metas)):
            d = dets[k].cpu().numpy()
            idx = keep[k].cpu()
            gt_xyxy = np.empty((0, 4), dtype=np.float32)
            if len(gt):
                cx, cy, bw, bh = gt[:, 1] * w, gt[:, 2] * h, gt[:, 3] * w, gt[:, 4] * h
                gt_xyxy = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1) * r
                gt_xyxy += np.array([left, top, left, top], dtype=np.float32)
            tp = match(d[:, :4], d[:, 5].astype(int), d[:, 4], gt_xyxy, gt[:, 0].astype(int))
            out["img"].append(np.full(len(d), start + k))
            out["conf"].append(d[:, 4])
            out["cls"].append(d[:, 5].astype(int))
            out["tp"].append(tp)
            cls_idx = d[:, 5].astype(int)
            nan = np.full(len(d), np.nan)
            out["vacuity"].append(d[:, 6] if is_edl == "dirichlet" else nan)  # cột sau x1,y1,x2,y2,conf,cls
            rows = np.arange(len(d))
            out["beta_u"].append(d[rows, 6 + cls_idx] if is_edl == "beta" else nan)
            out["beta_1-p"].append(1 - d[rows, 6 + nc + cls_idx] if is_edl == "beta" else nan)
            out["dfl_entropy"].append(entropy[k, idx].cpu().numpy())
        print(f"\r{weights.parent.parent.name}: {min(start + batch, len(items))}/{len(items)} ảnh", end="", flush=True)
    print()
    res = {k: np.concatenate(v) for k, v in out.items()}
    res["is_edl"] = is_edl
    return res


# ---------------------------------------------------------------- chỉ số
def auroc(score: np.ndarray, positive: np.ndarray) -> float | None:
    """AUROC của 'score cao = positive' (Mann-Whitney, xử lý giá trị trùng)."""
    n1, n0 = int(positive.sum()), int((~positive).sum())
    if n1 == 0 or n0 == 0:
        return None
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(s))
    r[order] = ranks
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def binned_auroc(score, fp, conf) -> float | None:
    """AUROC trung bình có trọng số trong từng khoảng confidence: đo thông tin NGOÀI confidence."""
    edges = np.unique(np.quantile(conf, np.linspace(0, 1, CONF_BINS + 1)))
    total, acc = 0, 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf <= hi)
        v = auroc(score[m], fp[m])
        if v is not None:
            acc += v * m.sum()
            total += m.sum()
    return float(acc / total) if total else None


def alarm_stats(passed, det_img, det_tp, n_img, pos_img):
    any_alarm = np.bincount(det_img[passed], minlength=n_img) > 0
    tp_alarm = np.bincount(det_img[passed & det_tp], minlength=n_img) > 0
    return tp_alarm, any_alarm


def best_threshold(r, imgs_sel, pos, target, use_unc):
    """Trên các ảnh imgs_sel: tìm ngưỡng có FPR thấp nhất với recall >= target."""
    sel = np.isin(r["img"], imgs_sel)
    conf, unc = r["conf"][sel], r["unc"][sel] if use_unc else None
    t1s = np.unique(np.quantile(conf, np.linspace(0, 0.995, 120)))
    t2s = np.unique(np.quantile(unc, np.linspace(0.05, 1, 25))) if use_unc else [np.inf]
    pos_sel, neg_sel = imgs_sel[pos[imgs_sel]], imgs_sel[~pos[imgs_sel]]
    best = None
    for t2 in t2s:
        for t1 in t1s:
            passed = (r["conf"] >= t1) & ((r["unc"] <= t2) if use_unc else True)
            tp_alarm, any_alarm = alarm_stats(passed, r["img"], r["tp"], len(pos), pos)
            rec = tp_alarm[pos_sel].mean()
            if rec < target:
                break  # t1 tăng thì recall chỉ giảm
            fpr = any_alarm[neg_sel].mean()
            if best is None or fpr < best[0] or (fpr == best[0] and rec > best[1]):
                best = (fpr, rec, float(t1), float(t2))
    return best


def alarm_eval(r, pos, target, use_unc, seed=3407):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(pos))
    halves = [np.sort(perm[: len(perm) // 2]), np.sort(perm[len(perm) // 2:])]
    folds = []
    for a, b in ((0, 1), (1, 0)):
        found = best_threshold(r, halves[a], pos, target, use_unc)
        if found is None:
            return None
        _, _, t1, t2 = found
        passed = (r["conf"] >= t1) & ((r["unc"] <= t2) if use_unc else True)
        tp_alarm, any_alarm = alarm_stats(passed, r["img"], r["tp"], len(pos), pos)
        hb = halves[b]
        folds.append({"recall": float(tp_alarm[hb[pos[hb]]].mean()), "fpr": float(any_alarm[hb[~pos[hb]]].mean()),
                      "t_conf": t1, "t_unc": None if not use_unc else t2})
    return {"recall": float(np.mean([f["recall"] for f in folds])), "fpr": float(np.mean([f["fpr"] for f in folds])),
            "folds": folds}


def analyze(name: str, r: dict, pos: np.ndarray) -> dict:
    fp = ~r["tp"]
    scores = {"1-confidence": 1 - r["conf"], "dfl_entropy": r["dfl_entropy"]}
    if r["is_edl"] == "dirichlet":
        scores["vacuity"] = r["vacuity"]
    if r["is_edl"] == "beta":
        scores["beta_u"] = r["beta_u"]
        scores["beta_1-p"] = r["beta_1-p"]
    rep = {"detections": int(len(fp)), "tp": int(r["tp"].sum()), "fp": int(fp.sum()), "scores": {}}
    hi = r["conf"] >= 0.25
    for k, s in scores.items():
        rep["scores"][k] = {
            "corr_with_1-conf": None if k == "1-confidence" else float(np.corrcoef(s, 1 - r["conf"])[0, 1]),
            "auroc_fp_all": auroc(s, fp),
            "auroc_fp_conf>=0.25": auroc(s[hi], fp[hi]),
            "auroc_fp_within_conf_bins": None if k == "1-confidence" else binned_auroc(s, fp, r["conf"]),
        }
    rep["alarm"] = {}
    for unc_name in [None] + [k for k in scores if k != "1-confidence"]:
        rr = dict(r, unc=scores[unc_name] if unc_name else None)
        label = "confidence" if unc_name is None else f"confidence+{unc_name}"
        rep["alarm"][label] = {f"recall>={t}": alarm_eval(rr, pos, t, unc_name is not None) for t in TARGETS}
    return rep


def fmt(v):
    return "  -  " if v is None else f"{v:.3f}"


def main() -> None:
    os.chdir(ROOT)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", default="auto", help="Checkpoint YOLO11n đối chứng")
    ap.add_argument("--edl", default="runs/proposed/yolo11n_edl-3/weights/best.pt")
    ap.add_argument("--edl-beta", default="auto",
                    help="Tự tìm checkpoint Beta từ lượt đã hoàn thành hoặc thư mục mô hình chính")
    ap.add_argument("--data", default="data.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="runs/uncertainty_analysis")
    args = ap.parse_args()
    if args.baseline == "auto":
        args.baseline = baseline_checkpoint()
    if args.edl_beta == "auto":
        args.edl_beta = beta_checkpoint()
    checkpoints = {}
    for name, w in (("baseline", args.baseline), ("edl", args.edl), ("edl_beta", args.edl_beta)):
        if not w:
            continue
        path = Path(w)
        if path.is_file():
            checkpoints[name] = path
        else:
            print(f"Bỏ qua {name}, không thấy {path}")
    if not checkpoints:
        ap.error("Không tìm thấy checkpoint nào. Kiểm tra --baseline, --edl hoặc --edl-beta.")
    device = torch.device(f"cuda:{args.device}" if args.device.isdigit() else args.device)

    items = val_items(Path(args.data))
    pos = np.array([len(gt) > 0 for _, gt in items])
    print(f"Validation: {len(items)} ảnh, {pos.sum()} ảnh có khói/lửa, {(~pos).sum()} ảnh âm tính")
    report = {"split": "val", "images": len(items), "positive_images": int(pos.sum()),
              "negative_images": int((~pos).sum()), "imgsz": args.imgsz, "models": {}}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, path in checkpoints.items():
        r = collect(path, items, args.imgsz, device, args.batch)
        report["models"][name] = {"weights": str(path), **analyze(name, r, pos)}
        if name == "edl_beta":
            csv_path = out / "e1_detection_details.csv"
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=[
                    "image", "class_id", "confidence", "result", "alpha", "beta", "p", "u",
                    "evidence_positive", "evidence_negative",
                ])
                writer.writeheader()
                for i in range(len(r["conf"])):
                    u = float(r["beta_u"][i])
                    p = float(1 - r["beta_1-p"][i])
                    if not np.isfinite(u) or not np.isfinite(p) or u <= 0:
                        continue
                    strength = 2.0 / u
                    alpha = p * strength
                    beta = (1 - p) * strength
                    image_path = items[int(r["img"][i])][0]
                    writer.writerow({
                        "image": str(image_path),
                        "class_id": int(r["cls"][i]),
                        "confidence": float(r["conf"][i]),
                        "result": "TP" if r["tp"][i] else "FP",
                        "alpha": alpha,
                        "beta": beta,
                        "p": p,
                        "u": u,
                        "evidence_positive": alpha - 1,
                        "evidence_negative": beta - 1,
                    })
            print(f"Đã lưu dữ liệu chi tiết: {csv_path}")

    (out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 1-2. Điểm bất định phân biệt detection SAI (FP) với ĐÚNG (TP) ===")
    print("AUROC 0,5 = không phân biệt được. Cột 'trong khoảng conf' gần 0,5 = không thêm gì ngoài confidence.")
    print(f"{'mô hình':9s} {'điểm':13s} {'tương quan 1-conf':>18s} {'AUROC tất cả':>13s} {'AUROC conf≥.25':>15s} {'trong khoảng conf':>18s}")
    for m, rep in report["models"].items():
        for k, s in rep["scores"].items():
            print(f"{m:9s} {k:13s} {fmt(s['corr_with_1-conf']):>18s} {fmt(s['auroc_fp_all']):>13s} "
                  f"{fmt(s['auroc_fp_conf>=0.25']):>15s} {fmt(s['auroc_fp_within_conf_bins']):>18s}")
    print("\n=== 3. Báo động giả trên ảnh âm tính ở recall mục tiêu (ngưỡng chọn trên nửa kia) ===")
    print(f"{'mô hình':9s} {'bộ lọc':28s} " + " ".join(f"{'recall≥' + str(t):>22s}" for t in TARGETS))
    for m, rep in report["models"].items():
        for f, res in rep["alarm"].items():
            cells = []
            for t in TARGETS:
                v = res[f"recall>={t}"]
                cells.append("không đạt" if v is None else f"FPR {v['fpr']:.3f} (R {v['recall']:.3f})")
            print(f"{m:9s} {f:28s} " + " ".join(f"{c:>22s}" for c in cells))
    print(f"\nĐã lưu: {out / 'summary.json'}")


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    main()
