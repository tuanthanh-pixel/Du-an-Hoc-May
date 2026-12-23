"""Write a compact E8b validation report after training."""


def estimate(row, scale=1):
    value = f"{scale * row['estimate']:+.4f}"
    if row["ci95"] is None:
        return value + " (không đủ mẫu)"
    lo, hi = row["ci95"]
    return f"{value} [{scale*lo:+.4f}, {scale*hi:+.4f}]"


def interpretation(ensemble, paired):
    aucs = ensemble["conditional"]["all"]
    signal = aucs["u_only"]
    reached = "đạt" if signal["estimate"] >= .60 else "chưa đạt"
    lines = ["", "## Đóng góp của độ bất đồng", "",
             f"Điểm chỉ dùng bất đồng {reached} mốc thăm dò 0,60 theo ước lượng điểm. "
             f"Chênh lệch Conditional AUROC so với 1 − confidence là {estimate(aucs['u_only_minus_B'])}."]
    for new, ref in (("C", "B"), ("E", "D")):
        policies = [ensemble["policies"][key] for key in (new, ref)]
        comparison = paired[f"{new}_vs_{ref}"]
        delta = aucs[f"{new}_minus_{ref}"]["ci95"]
        reduction = comparison["fpr_reduction"]["ci95"]
        change = comparison["recall_change"]["estimate"]
        box = ("xếp hạng hộp sai tốt hơn" if delta and delta[0] > 0
               else "xếp hạng hộp sai kém hơn" if delta and delta[1] < 0
               else "chưa có bằng chứng ổn định về thay đổi xếp hạng hộp sai")
        if not all(f["calibration_feasible"] for p in policies for f in p["folds"]):
            alert = "có phần không thể hiệu chỉnh đủ recall"
        elif not all(p["target_met"] for p in policies):
            alert = "ít nhất một nhóm chưa đạt recall 90%"
        elif reduction and reduction[0] > 0 and change >= 0:
            alert = "FPR giảm và recall quan sát được không giảm"
        elif reduction and reduction[0] > 0:
            alert = "FPR giảm cùng với recall quan sát được"
        elif reduction and reduction[1] < 0:
            alert = "FPR tăng"
        else:
            alert = "chưa có bằng chứng ổn định về thay đổi FPR"
        lines.append(f"- {new} so với {ref} cho thấy {box}. Về cảnh báo, {alert}.")
    return lines


def markdown(report):
    timing = report["timing"]
    lines = ["# E8b trên D-Fire validation", "",
             f"{report['images']} ảnh, {report['groups']} nhóm pHash. Mục tiêu recall 90%. "
             "Kết quả ngoài phần học, không dùng tập test.", "",
             "| Nhóm | Recall | Khói | Lửa | Báo giả | FPR | Conditional AUROC |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    warnings = []
    for section in ("A", "ensemble"):
        if section not in report:
            continue
        block = report[section]
        for key, m in block["policies"].items():
            auc = block["conditional"]["all"][key]["estimate"]
            lines.append(f"| {key} | {m['recall']:.2%} | {m['smoke_recall']:.2%} | "
                         f"{m['fire_recall']:.2%} | {m['false_alarms']} | {m['fpr']:.2%} | {auc:.4f} |")
            if not m["target_met"]:
                warnings.append(f"{key} chưa đạt recall 90%.")
            for f in m["folds"]:
                if not f["calibration_feasible"]:
                    warnings.append(f"{key} phần {f['fold']} không thể hiệu chỉnh đủ recall. "
                                    "Đã cảnh báo mọi ảnh có ứng viên.")
    if warnings:
        lines.extend(["", *["- " + w for w in warnings]])
    if "ensemble" in report:
        ens = report["ensemble"]
        aucs = ens["conditional"]["all"]
        lines.extend(["", "## Tín hiệu bất định", "",
                      "| Tín hiệu | Spearman với 1 − confidence | Conditional AUROC và khoảng 95% |",
                      "|---|---:|---:|"])
        for name, rho in ens["spearman_vs_one_minus_confidence"].items():
            value = "n/a" if rho is None else f"{rho:.4f}"
            lines.append(f"| {name} | {value} | {estimate(aucs[name])} |")
        lines.extend(["", "## So sánh ghép cặp", "",
                      "| So sánh | Giảm FPR (điểm %) | Đổi recall (điểm %) | Tăng Conditional AUROC | Lượt bootstrap hợp lệ |",
                      "|---|---:|---:|---:|---:|"])
        for name, row in report["paired"].items():
            delta = aucs.get(name.replace("_vs_", "_minus_"))
            lines.append(f"| {name} | {estimate(row['fpr_reduction'], 100)} | "
                         f"{estimate(row['recall_change'], 100)} | {estimate(delta) if delta else '—'} | "
                         f"{row['fpr_reduction']['valid']}/{report['bootstrap']} |")
        lines.extend(["", "C so với B và E so với D đo phần tăng thêm khi dùng độ bất đồng. "
                      "B so với A còn thay đổi tập hộp. Kiểm tra cả recall thực đạt và khoảng 95%. "
                      "Khoảng chứa 0 chưa cho thấy khác biệt ổn định. Bootstrap theo nhóm pHash, "
                      "giữ cố định hệ số và hiệu chỉnh lại ngưỡng trên từng mẫu khả thi."])
        lines.extend(interpretation(ens, report["paired"]))
    lines.extend(["", "## Tốc độ", "", f"Thiết bị {timing['device']}. "
                  "Đo theo từng ảnh từ tiền xử lý đến ghép hộp, bỏ 10 ảnh đầu. "
                  "Chưa gồm đọc ảnh, hồi quy và hiển thị.", ""])
    for key, fps in timing["fps"].items():
        lines.append(f"- {key} đạt {fps:.2f} FPS.")
    if timing["peak_allocated_mib"] is not None:
        lines.append(f"- Đỉnh bộ nhớ GPU do PyTorch cấp phát {timing['peak_allocated_mib']:.1f} MiB.")
    return "\n".join(lines) + "\n"
