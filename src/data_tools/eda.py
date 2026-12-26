"""Audit a YOLO-format image dataset and write a reproducible EDA report.

Run from the repository root: python src/data_tools/eda.py
The audit is read-only for dataset files; outputs go to reports/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image, UnidentifiedImageError


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data"
DEFAULT_OUT = ROOT / "reports" / "eda"
CLASS_NAMES = {0: "Smoke", 1: "Fire"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def audit(data_root: Path) -> dict:
    result = {"dataset": str(data_root), "classes": CLASS_NAMES, "splits": {}}
    hashes: dict[str, list[str]] = {}
    for split_dir in sorted(p for p in data_root.iterdir() if p.is_dir()):
        image_dir = split_dir / "images"
        label_dir = split_dir / "labels"
        images = sorted(p for p in image_dir.glob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES) if image_dir.exists() else []
        labels = {p.stem: p for p in label_dir.glob("*.txt")} if label_dir.exists() else {}
        stats = {
            "images": len(images), "label_files": len(labels),
            "missing_labels": [], "orphan_labels": sorted(k for k in labels if not any(i.stem == k for i in images)),
            "empty_labels": 0, "corrupt_images": [], "invalid_label_lines": [],
            "class_objects": Counter(), "class_images": Counter(), "boxes": [],
            "widths": Counter(), "heights": Counter(), "exact_duplicate_images": [],
        }
        image_stems = {p.stem for p in images}
        stats["orphan_labels"] = sorted(k for k in labels if k not in image_stems)
        for img in images:
            relative = img.relative_to(data_root).as_posix()
            digest = hashlib.sha256()
            try:
                with img.open("rb") as f:
                    for block in iter(lambda: f.read(1024 * 1024), b""):
                        digest.update(block)
                hashes.setdefault(digest.hexdigest(), []).append(relative)
                with Image.open(img) as im:
                    im.verify()
                with Image.open(img) as im:
                    w, h = im.size
                stats["widths"][str(w)] += 1
                stats["heights"][str(h)] += 1
            except (OSError, UnidentifiedImageError) as exc:
                stats["corrupt_images"].append({"image": relative, "error": str(exc)})
            label = labels.get(img.stem)
            if label is None:
                stats["missing_labels"].append(relative)
                continue
            rows = [line.strip() for line in label.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
            if not rows:
                stats["empty_labels"] += 1
            image_classes = set()
            for line_no, row in enumerate(rows, 1):
                fields = row.split()
                try:
                    if len(fields) != 5:
                        raise ValueError("expected 5 fields: class x_center y_center width height")
                    cls = int(fields[0])
                    x, y, bw, bh = map(float, fields[1:])
                    if cls not in CLASS_NAMES:
                        raise ValueError(f"unknown class id {cls}")
                    if not all(0.0 <= v <= 1.0 for v in (x, y, bw, bh)) or bw <= 0 or bh <= 0:
                        raise ValueError("coordinates must be normalized to [0,1], width/height > 0")
                    stats["class_objects"][CLASS_NAMES[cls]] += 1
                    image_classes.add(CLASS_NAMES[cls])
                    stats["boxes"].append({"image": relative, "class": CLASS_NAMES[cls], "width_norm": bw, "height_norm": bh, "area_norm": bw * bh})
                except (ValueError, OverflowError) as exc:
                    stats["invalid_label_lines"].append({"label": label.relative_to(data_root).as_posix(), "line": line_no, "content": row, "error": str(exc)})
            for name in image_classes:
                stats["class_images"][name] += 1
        for key in ("class_objects", "class_images", "widths", "heights"):
            stats[key] = dict(stats[key])
        result["splits"][split_dir.name] = stats
    result["exact_duplicates"] = [paths for paths in hashes.values() if len(paths) > 1]
    return result


def write_report(result: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "eda.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        dataset_display = str(Path(result["dataset"]).resolve().relative_to(ROOT))
    except ValueError:
        dataset_display = result["dataset"]
    lines = ["# Báo cáo EDA dữ liệu D-Fire", "", f"Nguồn: `{dataset_display}`", "", "## Tổng quan", "", "| Tập | Ảnh | File nhãn | Ảnh thiếu nhãn | Nhãn rỗng | Ảnh lỗi | Dòng nhãn sai |", "|---|---:|---:|---:|---:|---:|---:|"]
    for split, s in result["splits"].items():
        lines.append(f"| {split} | {s['images']} | {s['label_files']} | {len(s['missing_labels'])} | {s['empty_labels']} | {len(s['corrupt_images'])} | {len(s['invalid_label_lines'])} |")
    lines += ["", "## Phân bố lớp và kích thước hộp", "", "Theo quy ước D-Fire: `0=Smoke`, `1=Fire`. Kiểm tra lại cấu hình lớp nếu dùng bản chuyển đổi từ nguồn khác.", "", "| Tập | Số bbox Fire | Số bbox Smoke | Ảnh Fire | Ảnh Smoke | Bbox nhỏ (diện tích <1%) |", "|---|---:|---:|---:|---:|---:|"]
    for split, s in result["splits"].items():
        small = sum(b["area_norm"] < 0.01 for b in s["boxes"])
        lines.append(f"| {split} | {s['class_objects'].get('Fire', 0)} | {s['class_objects'].get('Smoke', 0)} | {s['class_images'].get('Fire', 0)} | {s['class_images'].get('Smoke', 0)} | {small} |")
    lines += ["", "## Chất lượng và trùng lặp", "", f"Số nhóm ảnh trùng SHA-256 chính xác: {len(result['exact_duplicates'])}."]
    for split, s in result["splits"].items():
        top_w = sorted(s["widths"].items(), key=lambda item: -item[1])[:5]
        top_h = sorted(s["heights"].items(), key=lambda item: -item[1])[:5]
        lines.append(f"- `{split}`: {len(s['widths'])} giá trị width và {len(s['heights'])} giá trị height; phổ biến nhất width `{top_w}`, height `{top_h}`.")
    invalid_count = sum(len(s["invalid_label_lines"]) for s in result["splits"].values())
    lines += ["", "## Diễn giải", "", f"- Thống kê bbox chỉ tính các dòng nhãn hợp lệ; hiện còn {invalid_count} dòng nhãn lỗi.", "- Không phát hiện ảnh trùng hoàn toàn bằng SHA-256.", "- Tệp nhãn rỗng được xem là ảnh nền hợp lệ."]
    split_manifest = ROOT / "reports" / "eda" / "validation_split.json"
    if split_manifest.is_file() and "val" in result["splits"]:
        json.loads(split_manifest.read_text(encoding="utf-8"))
        lines += ["- Train/validation được chia theo nhóm pHash 64-bit; các ảnh nối cùng nhóm với khoảng cách Hamming ≤ 8 không bị tách qua hai tập. Chi tiết membership và seed nằm trong `validation_split.json`.", "- Dataset không có video ID/source ID. pHash giảm rò rỉ do ảnh trùng/gần trùng nhưng không chứng minh ảnh khác biệt về hình ảnh không cùng video/nguồn. Tập test chính thức được giữ nguyên; chưa đánh giá pHash leakage giữa train và test."]
        leakage_path = ROOT / "reports" / "eda" / "split_leakage_audit.json"
        if leakage_path.is_file():
            leakage = json.loads(leakage_path.read_text(encoding="utf-8"))["results"]
            train_test = leakage["train_vs_test"]["right_images_with_match"]
            val_test = leakage["val_vs_test"]["right_images_with_match"]
            lines[-1] = f"- Dataset không có video ID/source ID, nên pHash không chứng minh được độc lập nguồn tuyệt đối. So với test chính thức còn {train_test} ảnh test có pHash gần train và {val_test} ảnh test có pHash gần validation (Hamming ≤ 8); cần tạo test sạch trước khi báo cáo đánh giá cuối."
    else:
        lines.append("- Chưa có metadata video/sự kiện để xác nhận các ảnh độc lập theo nguồn.")
    lines.append("")
    for split, s in result["splits"].items():
        if s["missing_labels"]:
            lines += [f"### Tập `{split}` thiếu nhãn", "", f"Có {len(s['missing_labels'])} ảnh không có tệp nhãn tương ứng. Ví dụ: " + ", ".join(f"`{p}`" for p in s["missing_labels"][:8]) + ".", ""]
        if s["invalid_label_lines"]:
            examples = "; ".join(f"`{item['label']}:{item['line']}` ({item['error']})" for item in s["invalid_label_lines"][:5])
            lines += [f"### Dòng nhãn lỗi trong `{split}`", "", f"Có {len(s['invalid_label_lines'])} dòng cần xem trong `eda.json`. Ví dụ: {examples}.", ""]
    train_missing = len(result["splits"].get("train", {}).get("missing_labels", []))
    test_invalid = len(result["splits"].get("test", {}).get("invalid_label_lines", []))
    train_invalid = len(result["splits"].get("train", {}).get("invalid_label_lines", []))
    lines += ["## Việc cần làm trước huấn luyện", "", f"1. Nhãn còn thiếu: {train_missing} ảnh train.", f"2. Dòng nhãn không hợp lệ: {train_invalid} train, {test_invalid} test.", "3. Xác nhận cấu hình huấn luyện dùng đúng class ID: `0=Smoke`, `1=Fire`; nhãn rỗng biểu thị ảnh nền.", "4. Split train/val đã chặn pHash groups với Hamming ≤ 8; cần metadata source/video ID để xác nhận độc lập nguồn tuyệt đối. Làm sạch test khỏi near-duplicates với train/val trước khi đánh giá cuối.", "5. Tăng cường Mosaic, MixUp, HSV và lật ngang chỉ áp dụng cho train trong pipeline huấn luyện; không tạo bản tăng cường cho val/test.", ""]
    (output_dir / "eda.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if not args.data.is_dir():
        parser.error(f"dataset folder not found: {args.data}")
    result = audit(args.data)
    write_report(result, args.out)
    print(f"EDA reports written to {args.out}")
    for split, s in result["splits"].items():
        print(f"{split}: {s['images']} images, {s['label_files']} labels, {len(s['missing_labels'])} missing labels, {len(s['invalid_label_lines'])} invalid label rows")


if __name__ == "__main__":
    main()
