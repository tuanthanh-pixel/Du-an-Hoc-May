"""Summarize validation outcomes without promoting review cases to detections."""
import json
from zipfile import ZIP_DEFLATED, ZipFile


def delta(item):
    value = f"{100*item['estimate']:+.3f}"
    if not item["ci95"]:
        return value
    lo, hi = item["ci95"]
    return f"{value} [{100*lo:+.3f}, {100*hi:+.3f}]"


def markdown(stats, blocked, audit):
    title = "Kiểm tra ngưỡng confidence" if audit else "Cảnh báo theo lớp"
    lines = [f"# E8d · {title}", "",
             f"Validation gồm {stats['images']} ảnh, {stats['groups']} nhóm pHash. "
             "Ngưỡng được hiệu chỉnh ngoài phần đánh giá, mục tiêu recall 90%.", "",
             f"H chặn {len(blocked)} ảnh có hộp đúng. Trong đó có "
             f"{(blocked.category == 'smoke').sum()} ảnh chỉ có khói, "
             f"{(blocked.category == 'fire').sum()} ảnh chỉ có lửa và "
             f"{(blocked.category == 'both').sum()} ảnh có cả hai. "
             f"{blocked.visible_tp.sum()} ảnh có hộp đúng đạt confidence từ 0,25.", "",
             "B dùng confidence trung bình. B_split thêm ngưỡng riêng và ràng buộc theo lớp."]
    if not audit:
        lines.extend(["H là đối chứng E8c. I và J dùng điểm ngữ cảnh theo lớp với ngưỡng chung. "
                      "K và L dùng lại lần lượt điểm I và J với ngưỡng riêng. J và L có thêm độ bất đồng."])
    lines.extend(["", "| Nhóm | Recall ảnh | Báo giả | FPR | Đúng lớp | Chỉ khói | Khói | Lửa |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for name, m in stats["policies"].items():
        fields = ("matched_recall", "smoke_only_trigger", "smoke_trigger", "fire_trigger")
        tail = " | ".join(f"{m[k]:.2%}" if k in m else "—" for k in fields)
        lines.append(f"| {name} | {m['recall']:.2%} | {m['false_alarms']} | {m['fpr']:.2%} | {tail} |")
    lines.extend(["", "Recall ảnh dùng tiêu chí E8. Bốn cột cuối yêu cầu lớp kích hoạt có hộp đúng. "
                  "H chỉ quyết định ở cấp ảnh. Ảnh chỉ có khói không cung cấp thời điểm khói xuất hiện.", ""])
    if audit:
        lines.append("Chỉ dùng điểm có sẵn và hiệu chỉnh ngưỡng. Chưa chạy mô hình mới hoặc bootstrap.")
    else:
        lines.extend(["## Chênh lệch theo điểm phần trăm và khoảng 95%", "",
                      "| Cặp | Giảm FPR | Đổi recall ảnh | Đổi recall chỉ khói | Lượt hợp lệ |",
                      "|---|---:|---:|---:|---:|"])
        for name, pair in stats["paired"].items():
            fpr = pair["fpr_reduction"]
            smoke = delta(pair["smoke_only_trigger"]) if "smoke_only_trigger" in pair else "—"
            lines.append(f"| {name} | {delta(fpr)} | {delta(pair['recall'])} | {smoke} | "
                         f"{fpr['valid']}/{stats['bootstrap']} |")
        lines.extend(["", "L so với K đo đóng góp của độ bất đồng. L so với J đo ảnh hưởng của quy tắc "
                      "ngưỡng theo lớp. Bootstrap ghép cặp theo pHash, giữ hệ số cố định và hiệu chỉnh "
                      "lại ngưỡng. Kiểm tra recall thực đạt và tỷ lệ lượt khả thi trước khi kết luận.",
                      "", "## Các ảnh thay đổi so với H", "",
                      "| Nhóm | Khôi phục có hộp đúng lớp | Mất so với H | Chỉ lớp khác kích hoạt |",
                      "|---|---:|---:|---:|"])
        for name, m in stats["policies"].items():
            if name != "H":
                lines.append(f"| {name} | {m['rescued_from_H']} | {m['lost_from_H']} | "
                             f"{m['wrong_class_only']} |")
        lines.append("\nĐối chiếu với H dùng tiêu chí đúng lớp chặt hơn cho phương án mới. "
                     "Đây là kết quả thăm dò trên validation đã dùng để đề xuất E8d.")
    return "\n".join(lines) + "\n"


def save(out, stats, rows, blocked, audit):
    out.mkdir(parents=True, exist_ok=True)
    dest = out / ("E8d_audit.zip" if audit else "E8d_results.zip")
    if dest.exists():
        raise FileExistsError(f"Choose a fresh --out directory to preserve {dest}")
    for key in stats["policies"]:
        blocked[key + "_alert"] = rows.loc[blocked.index, key + "_alert"]
        if key != "H":
            blocked[key + "_matched"] = (
                (rows[key+"_smoke"] & rows.smoke_tp) | (rows[key+"_fire"] & rows.fire_tp)
            ).loc[blocked.index]
    contents = {"README.md": markdown(stats, blocked, audit),
                "metrics.json": json.dumps(stats, indent=2, ensure_ascii=False, allow_nan=False),
                "alerts.csv": rows.to_csv(index=False), "blocked_H.csv": blocked.to_csv(index=False)}
    temp = dest.with_suffix(".tmp")
    with ZipFile(temp, "w", ZIP_DEFLATED) as z:
        for name, body in contents.items():
            z.writestr(name, body.encode("utf-8"))
    with ZipFile(temp) as z:
        if z.testzip() is not None:
            raise ValueError("E8d archive verification failed")
    temp.replace(dest)
    return dest
