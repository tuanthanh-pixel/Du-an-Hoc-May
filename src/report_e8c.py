"""Markdown summary for the E8c validation archive."""


def estimate(row, scale=1):
    value = f"{row['estimate']*scale:+.4f}"
    if row["ci95"] is None:
        return value + " (thiếu mẫu)"
    lo, hi = row["ci95"]
    return f"{value} [{lo*scale:+.4f}, {hi*scale:+.4f}]"


def markdown(stats):
    lines = ["# E8c · Độ bất đồng theo lớp và confidence", "",
             f"Validation gồm {stats['images']} ảnh và {stats['groups']} nhóm pHash. "
             "Đã kiểm tra lại quyết định D và E của E8b. Mục tiêu recall 90%.", "",
             "D dùng ngữ cảnh, E thêm độ bất đồng chung. F thêm phân nhóm vào D. "
             "G bổ sung độ bất đồng chung vào F. H dùng hệ số riêng cho khói và lửa "
             "ở hai vùng confidence chia tại 0,25.", "",
             "## Cảnh báo tự động", "",
             "| Nhóm | Recall | Khói | Lửa | Báo giả | FPR | Đạt 90% |",
             "|---|---:|---:|---:|---:|---:|---|"]
    for key, m in stats["policies"].items():
        lines.append(f"| {key} | {m['recall']:.2%} | {m['smoke_recall']:.2%} | "
                     f"{m['fire_recall']:.2%} | {m['false_alarms']} | {m['fpr']:.2%} | "
                     f"{'Có' if m['target_met'] else 'Chưa'} |")
    lines.extend(["", "## Chênh lệch theo điểm phần trăm và khoảng 95%", "",
                  "| Cặp | Giảm FPR | Thay đổi recall | Lượt hợp lệ |", "|---|---:|---:|---:|"])
    for key, pair in stats["paired"].items():
        reduction = pair["fpr_reduction"]
        lines.append(f"| {key} | {estimate(reduction, 100)} | {estimate(pair['recall_change'], 100)} | "
                     f"{reduction['valid']}/{stats['bootstrap']} |")
    h = stats["policies"]["H"]
    diff = stats["paired"]["H_vs_F"]["fpr_reduction"]
    if not h["target_met"]:
        note = "H chưa đạt recall 90%."
    elif not diff["ci95"] or diff["ci95"][0] <= 0:
        note = "H đạt recall 90% nhưng chưa chứng minh được giảm FPR so với F."
    else:
        note = "H đạt recall 90% và giảm FPR so với F trên validation."
    lines.extend(["", note, "So sánh ở cùng mục tiêu hiệu chỉnh. Kiểm tra recall thực đạt của từng nhóm. "
                  "Bootstrap theo nhóm pHash, hiệu chỉnh lại ngưỡng và giữ cố định hệ số.", "",
                  "## Conditional AUROC của điểm rủi ro hộp", "",
                  "| Vùng | Số cặp | F | G | H | H − F và khoảng 95% |", "|---|---:|---:|---:|---:|---:|"])
    for name, m in stats["conditional"].items():
        lines.append(f"| {name} | {m['pairs']} | {m['F']['estimate']:.4f} | {m['G']['estimate']:.4f} | "
                     f"{m['H']['estimate']:.4f} | {estimate(m['H_minus_F'])} |")
    review = stats["review"]
    lines.extend(["", "Các mô hình hộp F–H không dùng hình học vì bảng E8b thiếu tọa độ. "
                  "Chỉ so sánh trực tiếp trong F–H.", "", "## Ưu tiên kiểm tra", "",
                  f"Trong {review['pool']} ảnh có ứng viên mà D chưa cảnh báo, "
                  f"{review['missed_with_tp']} ảnh có hộp đúng. Xem 10% mỗi phần, làm tròn lên. "
                  "Các ảnh này không cộng vào recall tự động.", "",
                  "| Điểm | Cần xem | Có hộp đúng | Ảnh nền | Ảnh dương thiếu hộp đúng |",
                  "|---|---:|---:|---:|---:|"])
    for key, m in review["methods"].items():
        lines.append(f"| {key} | {m['checked']} | {m['with_tp']} | {m['background']} | "
                     f"{m['positive_without_tp']} |")
    lines.extend(["", "Các giả thuyết xuất phát từ E8b trên cùng validation. "
                  "Cần dữ liệu độc lập để xác nhận trước khi thay đổi demo.", ""])
    return "\n".join(lines)
