"""Chạy src/train_edl.py có thể dừng và chạy tiếp, kèm báo cáo tiến độ.

    python src/run_edl.py --mini     # thử cả quy trình trên máy thật, 1 epoch với 1% ảnh train
    python src/run_edl.py            # train thật, hoặc chạy tiếp nếu đang dở
    python src/run_edl.py --status   # chỉ cập nhật báo cáo
    python src/run_edl.py --test     # đánh giá test một lần, chỉ khi train xong và validation ổn
    Thêm --variant beta để chạy biến thể E1 (nhánh evidence Beta, src/edl_beta.py); trạng thái và báo cáo tách riêng.

Cấu hình, mô hình và metadata vẫn do src/train_edl.py và configs/edl_train.yaml quyết định.
Trừ --test, chỉ dùng train/validation.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import json
import math
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)  # data.yaml dùng đường dẫn tương đối
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs" / ".ultralytics"))
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--variant", choices=("dirichlet", "beta"), default="dirichlet")
VARIANT = _pre.parse_known_args()[0].variant
BETA = VARIANT == "beta"
REPORT = ROOT / ("BAO_CAO_TIEN_DO_EDL_BETA.md" if BETA else "BAO_CAO_TIEN_DO_EDL.md")
STATE = ROOT / "runs" / ("training_state_edl_beta.json" if BETA else "training_state_edl_v3.json")
TEST_NAME = "yolo11n_edl_beta_test" if BETA else "yolo11n_edl_test"
LAUNCHER = "CHAY_EDL_BETA.bat" if BETA else "CHAY_EDL.bat"
GUARD_EPOCH, GUARD_MAP50 = 3, 0.01  # baseline đạt mAP@50 = 0.34 ngay ở epoch 1
M50, M95 = "metrics/mAP50(B)", "metrics/mAP50-95(B)"
COLS = [("metrics/precision(B)", "Precision"), ("metrics/recall(B)", "Recall"), (M50, "mAP@50"), (M95, "mAP@50:95"),
        ("metrics/edl_posterior_class_ece_iou50", "ECE"), ("metrics/edl_vacuity_error_auroc_iou50", "AUROC vacuity")]
if BETA:
    COLS += [("metrics/edl_one_minus_p_error_auroc_iou50", "AUROC 1-p")]


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def load_state() -> dict:
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_state(**changes) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps({**load_state(), **changes, "updated": now()}, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, STATE)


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
    stat = Path(f"/proc/{int(pid)}/stat")
    return stat.is_file() and stat.read_text().rsplit(")", 1)[1].split()[0] != "Z"


def read_rows(run: str | None) -> list[dict]:
    path = Path(run) / "results.csv" if run else None
    if not path or not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        rows = [{k.strip(): v.strip() for k, v in r.items() if k and v} for r in csv.DictReader(f)]
    return [r for _, r in sorted({int(r["epoch"]): r for r in rows if r.get("epoch") and r.get(M95)}.items())]


def write_report() -> None:
    s = load_state()
    status = s.get("status", "chưa bắt đầu")
    if status == "đang chạy" and not alive(s.get("pid")):
        status = "bị ngắt giữa chừng"
    rows = read_rows(s.get("run"))
    out = [f"# Báo cáo tiến độ YOLO11n + EDL{' Beta (E1)' if BETA else ''}", "", f"- Cập nhật: {now()}", f"- Trạng thái: **{status}**",
           f"- Epoch đã xong: **{len(rows)}/{s.get('epochs', '?')}** (dừng sớm nếu 10 epoch liền không cải thiện)"]
    if s.get("run"):
        out += [f"- Batch: {s.get('batch')}, ảnh {s.get('imgsz')} px", f"- Thư mục run: `{s['run']}`"]
    if s.get("error"):
        out.append(f"- Lỗi gần nhất: `{s['error']}`")
    if rows:
        best = max(rows, key=lambda r: float(r[M95]))
        out += [f"- Tốt nhất tới giờ (validation): epoch {best['epoch']}, mAP@50:95 = {float(best[M95]):.4f}, mAP@50 = {float(best[M50]):.4f}",
                "- Baseline để so (validation, epoch 76): mAP@50:95 = 0.4019, mAP@50 = 0.7173",
                "", "## 10 epoch gần nhất", "", "| Epoch | " + " | ".join(t for _, t in COLS) + " |", "|" + "---:|" * (len(COLS) + 1)]
        out += [f"| {r['epoch']} | " + " | ".join(f"{float(r.get(k) or 'nan'):.4f}" for k, _ in COLS) + " |" for r in rows[-10:]]
    tips = {"hoàn thành": "Training đã xong. Xem validation ở trên; nếu ổn thì mở `CHAY_TEST_EDL.bat` để đánh giá test.",
            "đang chạy": "Đang chạy, không mở thêm lần nữa. Ctrl+C để dừng; chỉ mất epoch đang dở."}
    out += ["", "## Làm gì tiếp", "", tips.get(status, f"Mở `{LAUNCHER}` để chạy hoặc chạy tiếp."), "",
            "Số liệu trên là validation, không phải test.", ""]
    REPORT.write_text("\n".join(out), encoding="utf-8")


def usable(path: Path) -> bool | None:
    """True: chạy tiếp được; False: đã train xong; None: thiếu hoặc hỏng."""
    import torch
    if not path.is_file():
        return None
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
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
        raise SystemExit(f"Đã có epoch hoàn thành nhưng không đọc được checkpoint trong {last.parent}. Dừng lại để không train đè.")
    return last if ok else None


def on_start(trainer) -> None:
    save_state(status="đang chạy", pid=os.getpid(), run=str(Path(trainer.save_dir).resolve()), error=None,
               epochs=trainer.epochs, batch=trainer.batch_size, imgsz=trainer.args.imgsz)
    write_report()


def on_save(trainer) -> None:
    last = Path(trainer.last)
    tmp = last.with_name("last_safe.tmp")
    shutil.copy2(last, tmp)
    os.replace(tmp, last.with_name("last_safe.pt"))
    save_state()
    write_report()


def guard(trainer) -> None:
    """Dừng sớm khi mô hình không học, thay vì chạy hết hàng giờ như run EDL đầu tiên."""
    if trainer.epoch + 1 >= GUARD_EPOCH and float(trainer.metrics.get(M50, 0.0)) < GUARD_MAP50:
        raise RuntimeError(f"mAP@50 validation vẫn dưới {GUARD_MAP50} ở epoch {trainer.epoch + 1}: mô hình không học, tự dừng")


def run_test() -> None:
    s = load_state()
    rows = read_rows(s.get("run"))
    best = max((float(r[M50]) for r in rows), default=0.0)
    if s.get("status") != "hoàn thành":
        raise SystemExit("Chưa train xong EDL, không chạy test.")
    if best < 0.3:
        raise SystemExit(f"mAP@50 validation tốt nhất chỉ {best:.3f}. Cần xem lại trước khi dùng tập test.")
    out = ROOT / "runs" / "test_evaluation" / TEST_NAME
    if (out / "test_metrics.json").is_file():
        raise SystemExit(f"Đã đánh giá test rồi: {out / 'test_metrics.json'}")
    sys.path.insert(0, str(ROOT / "src"))
    import evaluate_test
    sys.argv = ["evaluate_test.py", "--weights", str(Path(s["run"]) / "weights" / "best.pt"), "--device", "0" if cuda() else "cpu",
                "--workers", "4", "--name", TEST_NAME]
    evaluate_test.main()


def cuda() -> bool:
    import torch
    return torch.cuda.is_available()


def base_class():
    if BETA:
        from src.edl_beta import BetaEDLYOLO
        return BetaEDLYOLO
    from src.edl_model import EDLYOLO
    return EDLYOLO


def mini(edl) -> None:
    """Chạy trọn train + validation + đánh giá cuối trên dữ liệu thật, ở thư mục riêng."""
    model = base_class()("yolo11n.pt")
    metrics = model.train(data=str(ROOT / "data.yaml"), epochs=1, fraction=0.01, imgsz=640, batch=8, workers=2, seed=3407,
                          project=str(ROOT / "runs" / "smoke"), name="edl_beta_mini" if BETA else "edl_mini", exist_ok=True, plots=True)
    summary = getattr(metrics, "edl_summary", None)
    if not isinstance(model.trainer.validator, edl.EDLDetectionValidator) or not summary:
        raise SystemExit("SMOKE TEST THẤT BẠI: validation không dùng EDLDetectionValidator.")
    if not all(math.isfinite(float(v)) for v in summary.values()):
        raise SystemExit(f"SMOKE TEST THẤT BẠI: chỉ số không hữu hạn {summary}")
    print(f"SMOKE TEST ĐẠT. {summary}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--mini", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--variant", choices=("dirichlet", "beta"), default="dirichlet")
    args, passthrough = ap.parse_known_args()  # tham số còn lại chuyển cho train_edl.py
    if args.status:
        write_report()
        print(REPORT.read_text(encoding="utf-8"))
        return
    if args.test:
        run_test()
        return
    state = load_state()
    if state.get("status") == "đang chạy" and alive(state.get("pid")):
        raise SystemExit(f"Training đang chạy rồi (PID {state['pid']}).")
    if state.get("status") == "hoàn thành" and not args.mini:
        write_report()
        raise SystemExit(f"Lần train EDL này đã hoàn thành. Xem {REPORT.name}.")

    import src.edl_model as edl
    if args.mini:
        mini(edl)
        return
    import src.train_edl as train_edl

    last = resumable(state.get("run"))
    print(f"Chạy tiếp từ {last}" if last else "Bắt đầu lần train mới", flush=True)

    class ResumableEDLYOLO(base_class()):
        def __init__(self, model, edl_config=None, **kwargs):
            super().__init__(str(last) if last else model, edl_config=edl_config, **kwargs)
            self.add_callback("on_train_start", on_start)
            self.add_callback("on_model_save", on_save)
            self.add_callback("on_fit_epoch_end", guard)

        def train(self, **config):
            return super().train(resume=True) if last else super().train(**config)

    train_edl.MODEL_CLASSES[VARIANT] = ResumableEDLYOLO
    sys.argv = ["train_edl.py", "--variant", VARIANT, *passthrough]
    if os.name == "nt":  # giữ máy không tự ngủ; hết hiệu lực khi tiến trình thoát
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    try:
        train_edl.main()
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
