"""E8e decision fixed in advance, evaluated only on the primary ten-draw policy."""
import json
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.alert_data import sha256
from src.evaluate_ensemble import CONTRASTS, evaluate
from src.evaluate_risk import group_weights, interval, split_folds

PRIMARY_KEY = "mc10"
PRIMARY_POLICY = "E"
MIN_HITS = 1762
MAX_FALSE = 31


def decision(policy, positives, negatives):
    if (positives, negatives) != (1942, 1332):
        raise ValueError("Different validation population, cannot compare with E8")
    hits = round(policy["recall"] * positives)
    false = policy["false_alarms"]
    feasible = all(f["calibration_feasible"] for f in policy["folds"])
    better = (hits >= MIN_HITS and false <= MAX_FALSE
              and (hits > MIN_HITS or false < MAX_FALSE))
    return dict(status="CONTINUE" if feasible and better else "STOP", hits=hits, false_alarms=false,
                feasible=feasible, min_hits=MIN_HITS, max_false=MAX_FALSE,
                primary=PRIMARY_KEY, policy=PRIMARY_POLICY)


def paired(counts, weights, pos):
    denom = np.column_stack((weights[:, ~pos].sum(1), weights[:, pos].sum(1))).astype(float)
    denom[denom == 0] = np.nan
    pairs = {}
    for new, ref in CONTRASTS:
        diff = (counts[new] - counts[ref]) / denom
        pairs[f"{new}_vs_{ref}"] = dict(fpr_reduction=interval(-diff[:, 0]),
                                        recall_change=interval(diff[:, 1]))
    return pairs


def summarize(data, timing, names, cats, groups, out):
    fold = split_folds(cats, groups)
    pos = cats != "background"
    if len(set(groups)) != 2090:
        raise ValueError("Changed validation groups")
    rows = pd.DataFrame(dict(image=names, group=groups, fold=fold, category=cats))
    report = dict(split="validation", images=len(names), groups=len(set(groups)), models={})
    with threadpool_limits(limits=1):
        for key, array in data.items():
            repeats = 1000 if key == PRIMARY_KEY else 0
            weights = group_weights(fold, groups, repeats, 3407)
            table, counts, scores, boxes = evaluate(array, cats, groups, fold, weights, key == "baseline")
            if key == "off":
                # Dropout is disabled, so there is no stochastic disagreement.
                table["policies"] = {k: table["policies"][k] for k in ("B", "D")}
                for region in table["conditional"].values():
                    for k in set(region) - {"pairs", "B", "D"}:
                        del region[k]
                table.pop("spearman_vs_one_minus_confidence")
                boxes = boxes[["image_id", "fold", "cls", "confidence", "tp", "B", "D"]]
            table.update(timing[key], bootstrap=repeats)
            if repeats:
                table["paired"] = paired(counts, weights, pos)
                report["decision"] = decision(table["policies"][PRIMARY_POLICY], int(pos.sum()), int((~pos).sum()))
            report["models"][key] = table
            for method in table["policies"]:
                for suffix in ("score", "alert"):
                    rows[f"{key}_{method}_{suffix}"] = scores[f"{method}_{suffix}"]
            if key in ("off", PRIMARY_KEY):
                boxes.to_csv(out / f"{key}_boxes.csv", index=False, encoding="utf-8")
            print(f"Evaluated {key}", flush=True)
    rows.to_csv(out / "alerts.csv", index=False, encoding="utf-8")
    return report


def markdown(report):
    d = report["decision"]
    lines = ["# E8e · MC-Dropout trên validation", "",
             f"**{d['status']}** với cấu hình chính 10 mẫu, ngữ cảnh và bất định. "
             f"Phát hiện đúng {d['hits']}/1.942 ảnh dương, báo giả {d['false_alarms']}/1.332 ảnh nền. "
             "Chỉ đi tiếp nếu đạt ít nhất 1.762 ảnh đúng và tối đa 31 báo giả, "
             "cải thiện ít nhất một chỉ số và mọi phần hiệu chỉnh khả thi.", "",
             "A là baseline ban đầu. B dùng confidence. C thêm bất định vào B. "
             "D dùng ngữ cảnh. E thêm bất định vào D. off là checkpoint đã fine-tune với Dropout tắt.", "",
             "| Cấu hình | Chính sách | Recall | Chỉ khói | Hiển thị đúng | Báo giả | FPR | Conditional AUROC |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for key, model in report["models"].items():
        for method, m in model["policies"].items():
            auc = model["conditional"]["all"][method]["estimate"]
            lines.append(f"| {key} | {method} | {m['recall']:.2%} | {m['smoke_only']:.2%} | "
                         f"{m['visible_recall']:.2%} | {m['false_alarms']} | {m['fpr']:.2%} | {auc:.4f} |")
    lines.extend(["", "## Phát hiện và tốc độ", "",
                  "| Cấu hình | mAP50 | mAP50–95 | FPS ước tính |", "|---|---:|---:|---:|"])
    for key, m in report["models"].items():
        lines.append(f"| {key} | {m['map50']:.4f} | {m['map50_95']:.4f} | {m['fps']:.2f} |")
    lines.extend(["", "mAP dùng cùng tiền xử lý 640 px và NMS cho mọi cấu hình. "
                  "FPS tính từ tiền xử lý đến chọn hộp, dùng lại đặc trưng, chưa gồm đọc ảnh và hiển thị.",
                  "", "## Đóng góp của bất định với 10 mẫu", ""])
    primary = report["models"][PRIMARY_KEY]
    for name, row in primary["paired"].items():
        for label, field in (("Giảm FPR", "fpr_reduction"), ("Đổi recall", "recall_change")):
            item = row[field]
            ci = item["ci95"]
            bounds = f"[{ci[0]*100:+.3f}, {ci[1]*100:+.3f}]" if ci else "không đủ mẫu"
            lines.append(f"- {name} · {label} {item['estimate']*100:+.3f} điểm phần trăm, "
                         f"khoảng 95% {bounds}, {item['valid']}/1.000 lượt hợp lệ.")
    lines.extend(["", "Chỉ đánh giá một lần fine-tune. Không có lượt fine-tune đối chứng không Dropout. "
                  "Quyết định so với E8 dùng ước lượng điểm trên validation, chưa phải kiểm chứng độc lập. "
                  "Không tự khởi chạy thêm thí nghiệm.", ""])
    return "\n".join(lines)


def package(out, best, report):
    report["checkpoint_sha256"] = sha256(best)
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    (out / "README.md").write_text(markdown(report), encoding="utf-8")
    dest = out / "E8e_results.zip"
    temp = dest.with_suffix(".tmp")
    with ZipFile(temp, "w", ZIP_DEFLATED) as archive:
        for name in ("README.md", "metrics.json", "alerts.csv", "off_boxes.csv", "mc10_boxes.csv",
                     "train/results.csv", "train/args.yaml"):
            archive.write(out / name, name)
        archive.write(best, "weights/best.pt")
    with ZipFile(temp) as archive:
        if archive.testzip() is not None:
            raise ValueError("E8e archive verification failed")
    temp.replace(dest)
    return dest
