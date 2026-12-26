"""Dựng thư mục data/ đúng split của dự án từ một bản D-Fire đã tải về.

    python src/data_tools/prepare_dfire.py --source <thư mục D-Fire>

- Ảnh test chính thức giữ nguyên; ảnh train/val của nguồn được gộp lại rồi chia
  theo reports/eda/validation_split.json, nên val giống hệt bản của nhóm.
- Dòng nhãn lỗi được xử lý như src/data_tools/repair_labels.py (bỏ hộp diện tích 0, cắt hộp
  tràn biên).
- Nguồn không bị sửa. Chỉ đổi tên thành data/ khi mọi số liệu khớp reports/eda/eda.md.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
# Số liệu trong reports/eda/eda.md: ảnh, hộp smoke (0), hộp fire (1).
EXPECTED = {"train": (13947, 7559, 9409), "val": (3274, 1984, 2398), "test": (4306, 2311, 2878)}


def fix_rows(text: str) -> tuple[list[str], int]:
    rows, changed = [], 0
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = line.split()
        cls = int(fields[0])
        cx, cy, w, h = map(float, fields[1:5])
        if len(fields) != 5 or cls not in (0, 1):
            raise ValueError(f"Dòng nhãn lạ: {line!r}")
        if w <= 0 or h <= 0:
            changed += 1
            continue
        if all(0.0 <= v <= 1.0 for v in (cx, cy, w, h)):
            rows.append(line.strip())
            continue
        x1, x2 = (min(1.0, max(0.0, v)) for v in (cx - w / 2, cx + w / 2))
        y1, y2 = (min(1.0, max(0.0, v)) for v in (cy - h / 2, cy + h / 2))
        changed += 1
        if x2 > x1 and y2 > y1:
            rows.append(f"{cls} {(x1+x2)/2:.10g} {(y1+y2)/2:.10g} {x2-x1:.10g} {y2-y1:.10g}")
    return rows, changed


def place(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)  # cùng ổ đĩa: không tốn thêm dung lượng
    except OSError:
        shutil.copy2(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True)
    args = ap.parse_args()
    final = ROOT / "data"
    if any((final / s / "images").is_dir() for s in EXPECTED):
        raise SystemExit(f"{final} đã có dữ liệu; không ghi đè.")

    manifest = json.loads((ROOT / "reports/eda/validation_split.json").read_text(encoding="utf-8"))
    val_stems = {Path(n).stem for n in manifest["validation_images"]}
    found: dict[str, tuple[Path, Path, bool]] = {}
    for image_dir in sorted(p for p in args.source.rglob("images") if p.is_dir()):
        label_dir = image_dir.parent / "labels"
        if not label_dir.is_dir():
            continue
        is_test = image_dir.parent.name.lower() == "test"
        for img in image_dir.iterdir():
            if img.suffix.lower() not in SUFFIXES:
                continue
            if img.stem in found:
                raise SystemExit(f"Ảnh trùng tên trong nguồn: {img.name}. Chỉ trỏ --source vào một bản D-Fire.")
            found[img.stem] = (img, label_dir / f"{img.stem}.txt", is_test)
    if not found:
        raise SystemExit(f"Không thấy cặp thư mục images/labels trong {args.source}.")

    tmp = ROOT / "outputs" / "data_dang_dung"
    if tmp.exists():
        shutil.rmtree(tmp)  # bản dựng dở của chính script này
    for split in EXPECTED:
        (tmp / split / "images").mkdir(parents=True)
        (tmp / split / "labels").mkdir(parents=True)
    images, boxes, missing, changed = Counter(), Counter(), [], 0
    for stem, (img, lab, is_test) in found.items():
        split = "test" if is_test else "val" if stem in val_stems else "train"
        if not lab.is_file():
            missing.append(img.name)
            continue
        rows, n = fix_rows(lab.read_text(encoding="utf-8-sig"))
        changed += n
        place(img, tmp / split / "images" / img.name)
        (tmp / split / "labels" / f"{stem}.txt").write_text("".join(r + "\n" for r in rows), encoding="utf-8")
        images[split] += 1
        for row in rows:
            boxes[split, int(row.split()[0])] += 1

    problems = [f"{len(missing)} ảnh thiếu nhãn"] if missing else []
    for split, want in EXPECTED.items():
        got = (images[split], boxes[split, 0], boxes[split, 1])
        print(f"{split}: ảnh={got[0]} smoke={got[1]} fire={got[2]} | kỳ vọng {want} | {'OK' if got == want else 'LỆCH'}")
        if got != want:
            problems.append(f"{split} lệch: {got} so với {want}")
    print(f"Dòng nhãn đã sửa: {changed}")
    if problems:
        raise SystemExit("KHÔNG dùng được để so sánh với kết quả của nhóm: " + "; ".join(problems)
                         + f"\nBản dựng để xem lại nằm ở {tmp}")
    final.mkdir(exist_ok=True)
    for split in EXPECTED:
        (tmp / split).rename(final / split)
    print(f"Xong: {final}")


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main()
