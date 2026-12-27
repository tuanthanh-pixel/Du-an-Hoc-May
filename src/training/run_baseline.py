"""Train baseline có thể dừng và chạy tiếp, kèm báo cáo tiến độ tự cập nhật.

    python -m src.training.run_baseline            # bắt đầu, hoặc chạy tiếp nếu đang dở
    python -m src.training.run_baseline --status   # chỉ cập nhật báo cáo, không train

Dùng nguyên cấu hình configs/baseline_train.yaml. Sau mỗi epoch, Ultralytics ghi
weights/last.pt và script này ghi lại BAO_CAO_TIEN_DO.md. Không đụng tới tập test.
"""
from __future__ import annotations

import argparse
import os
import platform
from pathlib import Path

from src.paths import ROOT
from src.training.config import load_config
from src.training.progress import (
    M50, M95, alive, backup_checkpoint, load_state, now, prepare_runner,
    read_rows, resumable, save_state, track_training,
)

REPORT = ROOT / "BAO_CAO_TIEN_DO.md"
STATE = ROOT / "runs" / "training_state.json"
COLS = [("epoch", "Epoch"), ("metrics/precision(B)", "Precision"), ("metrics/recall(B)", "Recall"),
        (M50, "mAP@50"), (M95, "mAP@50:95")]


def write_report() -> None:
    s = load_state(STATE)
    status = s.get("status", "chưa bắt đầu")
    if status == "đang chạy" and not alive(s.get("pid")):
        status = "bị ngắt giữa chừng"
    rows = read_rows(s.get("run"))
    total = s.get("epochs", "?")
    out = ["# Báo cáo tiến độ training", "", f"- Cập nhật báo cáo: {now()}", f"- Trạng thái: **{status}**",
           f"- Epoch đã xong: **{len(rows)}/{total}** (có thể dừng sớm nếu 10 epoch liền không cải thiện)"]
    if s:
        out += [f"- Thiết bị: {s.get('device')}", f"- Batch: {s.get('batch')}, ảnh {s.get('imgsz')} px",
                f"- Thư mục run: `{s.get('run')}`"]
    if s.get("error"):
        out.append(f"- Lỗi gần nhất: `{s['error']}`")
    if rows:
        best = max(rows, key=lambda r: float(r.get(M95) or 0))
        out += [f"- Tốt nhất tới giờ (validation): epoch {best['epoch']}, mAP@50:95 = {float(best[M95]):.4f}, mAP@50 = {float(best[M50]):.4f}",
                "", "## 10 epoch gần nhất", "", "| " + " | ".join(t for _, t in COLS) + " |", "|" + "---:|" * len(COLS)]
        for r in rows[-10:]:
            out.append("| " + " | ".join(r["epoch"] if k == "epoch" else f"{float(r.get(k) or 0):.4f}" for k, _ in COLS) + " |")
    out += ["", "## Làm gì tiếp", ""]
    if status == "hoàn thành":
        out.append("Training đã xong. Trọng số tốt nhất: `weights/best.pt` trong thư mục run. Bước sau: phân tích kết quả validation.")
    elif status == "đang chạy":
        out.append("Đang chạy, không mở thêm lần nữa. Muốn dừng: bấm Ctrl+C trong cửa sổ training; chỉ mất epoch đang chạy dở.")
    else:
        out.append("Chạy `python -m src.training.run_baseline` để tiếp tục từ `weights/last.pt`.")
    out += ["", "Số liệu trên là validation trong lúc train, không phải kết quả test.", ""]
    REPORT.write_text("\n".join(out), encoding="utf-8")


def main() -> None:
    prepare_runner()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--batch", type=int, help="chỉ dùng nếu hết bộ nhớ GPU")
    ap.add_argument("--workers", type=int, help="giảm nếu máy thiếu RAM")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "baseline_train.yaml")
    args = ap.parse_args()
    if args.status:
        write_report()
        print(REPORT.read_text(encoding="utf-8"))
        return

    state = load_state(STATE)
    if state.get("status") == "đang chạy" and alive(state.get("pid")):
        raise SystemExit(f"Training đang chạy rồi (PID {state['pid']}).")
    if state.get("status") == "hoàn thành":
        write_report()
        raise SystemExit("Lần train này đã hoàn thành. Xem BAO_CAO_TIEN_DO.md.")

    import torch
    from ultralytics import YOLO, __version__ as yolo_version
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit("PyTorch không thấy GPU. CPU cần khoảng 3 giờ/epoch nên script dừng ở đây.")
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    settings = load_config(args.config)
    model_name = settings.pop("model")
    extra = {k: v for k, v in (("batch", args.batch), ("workers", args.workers)) if v is not None}
    last = resumable(state.get("run"))

    def started(trainer) -> None:
        save_state(STATE, status="đang chạy", pid=os.getpid(), run=str(Path(trainer.save_dir).resolve()), error=None,
                   epochs=trainer.epochs, batch=trainer.batch_size, imgsz=trainer.args.imgsz, device=device,
                   versions={"ultralytics": yolo_version, "torch": torch.__version__, "cuda": torch.version.cuda,
                             "python": platform.python_version()})
        write_report()

    def saved(trainer) -> None:
        backup_checkpoint(Path(trainer.last))
        save_state(STATE)
        write_report()

    model = YOLO(str(last) if last else model_name)
    model.add_callback("on_train_start", started)
    model.add_callback("on_model_save", saved)
    print(f"Chạy tiếp từ {last}" if last else "Bắt đầu lần train mới", flush=True)
    with track_training(STATE, write_report):
        model.train(resume=True, **extra) if last else model.train(**{**settings, **extra})
    print(f"Báo cáo: {REPORT}")


if __name__ == "__main__":
    main()
