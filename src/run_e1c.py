"""E1c: đối chứng nhánh phụ BCE cho E1, 3 seed, chạy lần lượt, tự chạy tiếp khi bị ngắt.

    python src/run_e1c.py              # chạy (hoặc chạy tiếp) hàng đợi, phân tích validation và ghi BAO_CAO_E1C.md
    python src/run_e1c.py --status     # chỉ cập nhật BAO_CAO_E1C.md
    python src/run_e1c.py --seeds 3407 0 1   # mặc định

Mô hình: src/aux_bce.py, cấu hình configs/aux_bce_train.yaml (giống E1, chỉ thay loss evidential bằng BCE).
Run lưu ở runs/seeds/yolo11n_aux_bce_seed{seed}, dùng chung state với E1b (runs/seeds/state.json).
Chỉ dùng train/validation, không đọc tập test.

Tiêu chí đặt trước (docs/de-xuat-mo-hinh-va-uncertainty.md mục 5, E1c): "EDL có tác dụng" nếu ở cả 3 seed, báo động
giả mức ảnh của E1 (chỉ dùng confidence) thấp hơn E1c cùng seed ở cả recall 0,8 và 0,9. Nếu không, phần giảm báo
động giả của E1 không quy được cho loss evidential. Báo cáo cũng ghi E1c so với baseline cùng seed.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import run_seeds as rs  # noqa: E402  (đặt cwd, YOLO_CONFIG_DIR như E1b)

REPORT = ROOT / "BAO_CAO_E1C.md"
ANALYSIS = rs.PROJECT / "analysis_e1c"
TARGETS = (0.8, 0.9)


def analyze(seed: int, device: str) -> Path | None:
    aux = rs.PROJECT / rs.job_name("aux", seed) / "weights" / "best.pt"
    out = ANALYSIS / f"seed{seed}"
    if (out / "summary.json").is_file():
        return out / "summary.json"
    if not aux.is_file():
        return None
    print(f"\n=== Phân tích validation E1c seed {seed} ===", flush=True)
    subprocess.run([sys.executable, str(ROOT / "src" / "analyze_uncertainty.py"), "--baseline", "", "--edl", "",
                    "--edl-beta", "", "--aux", str(aux), "--device", device, "--out", str(out)], check=True)
    return out / "summary.json"


def read_json(*paths: Path) -> dict | None:
    for path in paths:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    return None


def best_of(*runs: Path) -> dict | None:
    for run in runs:
        best = rs.best_row(run)
        if best:
            return best
    return None


def reference(seed: int) -> tuple[dict | None, dict | None, dict | None]:
    """Phân tích validation đã có của baseline và E1 cùng seed, cùng dòng epoch tốt nhất của mỗi bên."""
    e1b = ROOT / "reports" / "edl" / "e1b"
    if seed == rs.ORIGINAL["seed"]:
        summary = read_json(rs.ORIGINAL["analysis"])
        return summary, rs.best_row(rs.ORIGINAL["baseline"]), best_of(
            rs.ORIGINAL["beta"], (ROOT / "reports" / "edl" / "results_yolo11n_edl_beta.csv"))
    summary = read_json(rs.PROJECT / "analysis" / f"seed{seed}" / "summary.json", e1b / f"uncertainty_analysis_val_seed{seed}.json")
    base = best_of(rs.PROJECT / rs.job_name("baseline", seed), (e1b / f"results_yolo11n_seed{seed}.csv"))
    beta = best_of(rs.PROJECT / rs.job_name("beta", seed), (e1b / f"results_yolo11n_edl_beta_seed{seed}.csv"))
    return summary, base, beta


def write_report(seeds: list[int]) -> None:
    state = rs.load_state()
    f = lambda v: "–" if v is None else f"{v:.4f}"  # noqa: E731
    m = lambda r: "–" if r is None else f"{float(r[rs.M95]):.4f}"  # noqa: E731
    lines = ["# Báo cáo E1c: nhánh phụ BCE (đối chứng) so với E1 (EDL Beta)", "", f"- Cập nhật: {rs.now()}",
             "- E1c giống hệt E1 (cùng nhánh cv4, cùng trọng số loss, cùng lịch train), chỉ thay loss evidential Beta + KL bằng BCE.",
             "- Báo động giả (FPR) = tỉ lệ ảnh âm tính bị báo cháy/khói, ngưỡng chọn trên một nửa validation, đo trên nửa kia, chỉ dùng confidence.",
             "", "## Tiến độ", "", "| Run | Trạng thái | Epoch | Tốt nhất (epoch) | mAP@50 | mAP@50:95 |", "|---|---|---:|---:|---:|---:|"]
    for seed in seeds:
        name = rs.job_name("aux", seed)
        job = state["jobs"].get(name, {})
        run = rs.PROJECT / name
        best = rs.best_row(run)
        cells = [best["epoch"], f"{float(best[rs.M50]):.4f}", f"{float(best[rs.M95]):.4f}"] if best else ["–"] * 3
        lines.append(f"| {name} | {job.get('status', 'chờ')} | {len(rs.read_rows(run))} | " + " | ".join(cells) + " |")
        if job.get("error"):
            lines.append(f"|  | lỗi: `{job['error']}` |  |  |  |  |")

    lines += ["", "## So sánh trên validation", "",
              "| Seed | mAP@50:95 baseline / E1 / E1c | FPR@R0,8 baseline / E1 / E1c | FPR@R0,9 baseline / E1 / E1c |",
              "|---:|---|---|---|"]
    edl_wins, aux_vs_base, means = [], [], {k: {t: [] for t in TARGETS} for k in ("baseline", "e1", "e1c")}
    for seed in seeds:
        ref, base_row, beta_row = reference(seed)
        aux_summary = read_json(ANALYSIS / f"seed{seed}" / "summary.json")
        aux_row = rs.best_row(rs.PROJECT / rs.job_name("aux", seed))
        vals = {t: (rs.fpr(ref, "baseline", t) if ref else None, rs.fpr(ref, "edl_beta", t) if ref else None,
                    rs.fpr(aux_summary, "aux_bce", t) if aux_summary else None) for t in TARGETS}
        lines.append(f"| {seed} | {m(base_row)} / {m(beta_row)} / {m(aux_row)} | "
                     + " | ".join(" / ".join(f(v) for v in vals[t]) for t in TARGETS) + " |")
        if all(v is not None for t in TARGETS for v in vals[t]):
            edl_wins.append(all(vals[t][1] < vals[t][2] for t in TARGETS))
            aux_vs_base.append(all(vals[t][2] < vals[t][0] for t in TARGETS))
            for t in TARGETS:
                for k, v in zip(("baseline", "e1", "e1c"), vals[t]):
                    means[k][t].append(v)
    if edl_wins:
        avg = lambda xs: sum(xs) / len(xs)  # noqa: E731
        lines.append("| TB | | " + " | ".join(" / ".join(f(avg(means[k][t])) for k in ("baseline", "e1", "e1c"))
                                              for t in TARGETS) + " |")

    lines += ["", "## Kết luận theo tiêu chí đặt trước", ""]
    if len(edl_wins) < len(seeds):
        lines.append(f"Chưa đủ dữ liệu: mới có {len(edl_wins)}/{len(seeds)} seed đủ cả baseline, E1 và E1c.")
    elif all(edl_wins):
        lines.append("**EDL có tác dụng:** ở mọi seed, E1 có báo động giả thấp hơn E1c cùng seed ở cả recall 0,8 và 0,9. "
                     "Phần giảm báo động giả của E1 đến từ loss evidential, không chỉ từ việc thêm nhánh phụ.")
    else:
        lines.append("**Không đạt:** ít nhất một seed E1 không thấp hơn E1c. Phần giảm báo động giả của E1 không quy được "
                     "riêng cho loss evidential.")
    if len(aux_vs_base) == len(seeds):
        n = sum(aux_vs_base)
        lines.append(f"\nThông tin thêm: E1c thấp hơn baseline cùng seed ở cả hai mức recall ở {n}/{len(seeds)} seed.")
    lines += ["", "Số liệu là validation; tập test chưa được dùng. Chi tiết: `runs/seeds/analysis_e1c/seed*/summary.json`.", ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[3407, 0, 1])
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--epochs", type=int, help="chỉ để thử nhanh")
    ap.add_argument("--imgsz", type=int, help="chỉ để thử nhanh")
    ap.add_argument("--batch", type=int, help="chỉ dùng nếu hết bộ nhớ GPU")
    ap.add_argument("--workers", type=int)
    args = ap.parse_args()
    if args.status:
        write_report(args.seeds)
        print(REPORT.read_text(encoding="utf-8"))
        return

    running = [n for n, j in rs.load_state()["jobs"].items() if j.get("status") == "đang chạy" and rs.alive(j.get("pid"))]
    if running:
        raise SystemExit(f"Đang có run chạy rồi: {running[0]}. Không mở thêm.")
    import torch

    device = args.device or ("0" if torch.cuda.is_available() else "cpu")
    overrides = {k: v for k, v in (("epochs", args.epochs), ("imgsz", args.imgsz), ("batch", args.batch),
                                     ("workers", args.workers)) if v is not None}
    if os.name == "nt":  # giữ máy không ngủ trong lúc chạy
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    try:
        for seed in args.seeds:
            rs.run_job("aux", seed, device, overrides)
            write_report(args.seeds)
            analyze(seed, device)
            write_report(args.seeds)
    except KeyboardInterrupt:
        print("\nĐã tạm dừng. Mở lại để chạy tiếp.")
    finally:
        write_report(args.seeds)
    print(f"Báo cáo: {REPORT}")


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    main()
