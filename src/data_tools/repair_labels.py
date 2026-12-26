"""Repair the malformed YOLO rows identified by reports/eda/eda.json.

Zero-area boxes are removed. Positive boxes crossing image boundaries are
clipped to the normalized image rectangle. Original rows are preserved in
reports/eda/label_repairs.json before the label files are changed.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def clamp(value: float) -> float:
    return min(1.0, max(0.0, value))


def main() -> None:
    data_root = ROOT / "data"
    eda_path = ROOT / "reports" / "eda" / "eda.json"
    if not eda_path.is_file():
        raise SystemExit("Run python src/data_tools/eda.py --data data first.")
    eda = json.loads(eda_path.read_text(encoding="utf-8"))
    invalid_by_file: dict[str, dict[int, dict]] = defaultdict(dict)
    for split in eda["splits"].values():
        for issue in split["invalid_label_lines"]:
            invalid_by_file[issue["label"]][issue["line"]] = issue

    audit = {"method": "Remove zero-area boxes; clip positive box corners to [0,1].", "files": []}
    for relative, issues in sorted(invalid_by_file.items()):
        path = data_root / Path(relative)
        original_text = path.read_text(encoding="utf-8-sig")
        original_lines = original_text.splitlines()
        output_lines: list[str] = []
        changes = []
        for line_no, line in enumerate(original_lines, 1):
            issue = issues.get(line_no)
            if issue is None:
                output_lines.append(line)
                continue
            fields = line.split()
            cls = int(fields[0])
            cx, cy, bw, bh = map(float, fields[1:])
            if not all(math.isfinite(v) for v in (cx, cy, bw, bh)):
                raise ValueError(f"Non-finite label values: {relative}:{line_no}")
            if bw <= 0 or bh <= 0:
                changes.append({"line": line_no, "before": line, "after": None, "action": "removed_zero_area_box"})
                continue
            x1, y1 = clamp(cx - bw / 2), clamp(cy - bh / 2)
            x2, y2 = clamp(cx + bw / 2), clamp(cy + bh / 2)
            if x2 <= x1 or y2 <= y1:
                changes.append({"line": line_no, "before": line, "after": None, "action": "removed_empty_after_clipping"})
                continue
            fixed = f"{cls} {(x1+x2)/2:.10g} {(y1+y2)/2:.10g} {x2-x1:.10g} {y2-y1:.10g}"
            output_lines.append(fixed)
            changes.append({"line": line_no, "before": line, "after": fixed, "action": "clipped_to_image_bounds"})
        new_text = "\n".join(output_lines) + ("\n" if original_text.endswith(("\n", "\r")) else "")
        path.write_text(new_text, encoding="utf-8")
        audit["files"].append({
            "label": relative,
            "sha256_before": hashlib.sha256(original_text.encode("utf-8")).hexdigest(),
            "sha256_after": hashlib.sha256(new_text.encode("utf-8")).hexdigest(),
            "changes": changes,
        })
    out = ROOT / "reports" / "eda" / "label_repairs.json"
    out.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Repaired {sum(len(f['changes']) for f in audit['files'])} label rows across {len(audit['files'])} files.")
    print(f"Repair log: {out}")


if __name__ == "__main__":
    main()
