"""Train baseline có thể dừng và chạy tiếp, kèm báo cáo tiến độ tự cập nhật.

    python src/run_training.py            # bắt đầu, hoặc chạy tiếp nếu đang dở
    python src/run_training.py --status   # chỉ cập nhật báo cáo, không train

Dùng nguyên cấu hình configs/baseline_train.yaml. Sau mỗi epoch, Ultralytics ghi
weights/last.pt và script này ghi lại BAO_CAO_TIEN_DO.md. Không đụng tới tập test.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import platform
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)  # data.yaml dùng đường dẫn tương đối
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs" / ".ultralytics"))
REPORT = ROOT / "BAO_CAO_TIEN_DO.md"
STATE = ROOT / "runs" / "training_state.json"
M50, M95 = "metrics/mAP50(B)", "metrics/mAP50-95(B)"
COLS = [("epoch", "Epoch"), ("metrics/precision(B)", "Precision"), ("metrics/recall(B)", "Recall"),
        (M50, "mAP@50"), (M95, "mAP@50:95")]


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def load_state() -> dict:
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_state(**changes) -> dict:
    state = {**load_state(), **changes, "updated": now()}
    STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, STATE)
    return state


def alive(pid: int | None) -> bool:
    if not pid:
        return False
    if os.name == "nt":
        k32 = ctypes.windll.kernel32
        k32.OpenProcess.restype = ctypes.c_void_p
        handle = k32.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        code = ctypes.c_ulong()
        k32.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code))
        k32.CloseHandle(ctypes.c_void_p(handle))
        return code.value == 259
    try:
        os.kill(int(pid), 0)
        stat = Path(f"/proc/{int(pid)}/stat")
        return not (stat.is_file() and stat.read_text().rsplit(")", 1)[1].split()[0] == "Z")
    except OSError:
        return False


def read_rows(run: str | None) -> list[dict]:
    path = Path(run) / "results.csv" if run else None
    if not path or not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        rows = [{k.strip(): v.strip() for k, v in r.items() if k and v} for r in csv.DictReader(f)]
    # Chạy lại một epoch sau khi khôi phục có thể ghi trùng dòng; giữ dòng mới nhất.
    return [r for _, r in sorted({int(r["epoch"]): r for r in rows if r.get("epoch") and r.get(M95)}.items())]


def write_report() -> None:
    s = load_state()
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
        out.append("Chạy `CHAY_TRAINING.bat` (hoặc `.venv\\Scripts\\python.exe src\\run_training.py`). Script tự tiếp tục từ `weights/last.pt`.")
    out += ["", "Số liệu trên là validation trong lúc train, không phải kết quả test.", ""]
    REPORT.write_text("\n".join(out), encoding="utf-8")


def usable(path: Path) -> bool | None:
    """True: chạy tiếp được; False: đã train xong; None: thiếu hoặc hỏng."""
    import torch
    if not path.is_file():
        return None
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:  # file ghi dở khi mất điện/bị tắt ngang
        print(f"Checkpoint hỏng: {path} ({type(exc).__name__})")
        return None
    return ckpt.get("epoch", -1) >= 0 and ckpt.get("optimizer") is not None


def resumable(run: str | None) -> Path | None:
    if not run:
        return None
    last = Path(run) / "weights" / "last.pt"
    safe = last.with_name("last_safe.pt")
    ok = usable(last)
    if ok is None and usable(safe):
        if last.exists():
            os.replace(last, last.with_name("last_hong.pt"))
        shutil.copy2(safe, last)
        print("Đã khôi phục last.pt từ bản dự phòng last_safe.pt")
        ok = True
    if ok is None and read_rows(run):
        raise SystemExit(f"Đã có epoch hoàn thành nhưng không đọc được checkpoint trong {last.parent}. "
                         "Dừng lại để không train đè từ đầu.")
    return last if ok else None


def main() -> None:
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

    state = load_state()
    if state.get("status") == "đang chạy" and alive(state.get("pid")):
        raise SystemExit(f"Training đang chạy rồi (PID {state['pid']}).")
    if state.get("status") == "hoàn thành":
        write_report()
        raise SystemExit("Lần train này đã hoàn thành. Xem BAO_CAO_TIEN_DO.md.")

    import torch
    import yaml
    from ultralytics import YOLO, __version__ as yolo_version
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit("PyTorch không thấy GPU. CPU cần khoảng 3 giờ/epoch nên script dừng ở đây.")
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_name = settings.pop("model")
    settings["data"] = str((ROOT / settings["data"]).resolve())
    settings["project"] = str((ROOT / settings["project"]).resolve())
    extra = {k: v for k, v in (("batch", args.batch), ("workers", args.workers)) if v is not None}
    last = resumable(state.get("run"))

    def started(trainer) -> None:
        save_state(status="đang chạy", pid=os.getpid(), run=str(Path(trainer.save_dir).resolve()), error=None,
                   epochs=trainer.epochs, batch=trainer.batch_size, imgsz=trainer.args.imgsz, device=device,
                   versions={"ultralytics": yolo_version, "torch": torch.__version__, "cuda": torch.version.cuda,
                             "python": platform.python_version()})
        write_report()

    def saved(trainer) -> None:
        last_pt = Path(trainer.last)
        tmp = last_pt.with_name("last_safe.tmp")
        shutil.copy2(last_pt, tmp)
        os.replace(tmp, last_pt.with_name("last_safe.pt"))
        save_state()
        write_report()

    if os.name == "nt":  # giữ máy không tự ngủ; hết hiệu lực khi tiến trình thoát
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    model = YOLO(str(last) if last else model_name)
    model.add_callback("on_train_start", started)
    model.add_callback("on_model_save", saved)
    print(f"Chạy tiếp từ {last}" if last else "Bắt đầu lần train mới", flush=True)
    try:
        model.train(resume=True, **extra) if last else model.train(**{**settings, **extra})
        save_state(status="hoàn thành", pid=None)
    except KeyboardInterrupt:
        save_state(status="tạm dừng", pid=None)
        print("\nĐã tạm dừng. Chạy lại để tiếp tục.")
    except BaseException as exc:
        save_state(status="lỗi", pid=None, error=f"{type(exc).__name__}: {exc}"[:300])
        raise
    finally:
        write_report()
    print(f"Báo cáo: {REPORT}")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    main()
