"""E1b: lặp lại baseline và E1 (EDL Beta) với seed khác, chạy lần lượt, tự chạy tiếp khi bị ngắt.

    python src/run_seeds.py              # chạy (hoặc chạy tiếp) hàng đợi, rồi phân tích validation và ghi báo cáo
    python src/run_seeds.py --status     # chỉ cập nhật BAO_CAO_E1B.md
    python src/run_seeds.py --seeds 0 1  # mặc định

Thứ tự: baseline seed 0, E1 seed 0, baseline seed 1, E1 seed 1 — mỗi cặp xong là có thể so sánh ngay.
Cấu hình lấy từ configs/baseline_train.yaml và configs/edl_beta_train.yaml, chỉ đổi seed, thư mục và tắt lưu
checkpoint định kỳ (save_period = -1) để tiết kiệm ổ đĩa. Chỉ dùng train/validation, không đọc tập test.

Tiêu chí giữ kết luận (đặt trước, docs/de-xuat-mo-hinh-va-uncertainty.md mục 5, E1b): với mọi seed, báo động giả
mức ảnh của E1 (chỉ dùng confidence) thấp hơn baseline cùng seed ở recall 0,8 và 0,9.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs" / ".ultralytics"))

PROJECT = ROOT / "runs" / "seeds"
STATE = PROJECT / "state.json"
REPORT = ROOT / "BAO_CAO_E1B.md"
CONFIGS = {"baseline": ROOT / "configs" / "baseline_train.yaml", "beta": ROOT / "configs" / "edl_beta_train.yaml",
           "aux": ROOT / "configs" / "aux_bce_train.yaml"}  # aux: đối chứng E1c, chạy bằng src/run_e1c.py
LABELS = {"baseline": "Baseline", "beta": "EDL Beta (E1)", "aux": "Nhánh phụ BCE (E1c)"}
JOB_PREFIX = {"baseline": "yolo11n", "beta": "yolo11n_edl_beta", "aux": "yolo11n_aux_bce"}
M50, M95 = "metrics/mAP50(B)", "metrics/mAP50-95(B)"
GUARD_EPOCH, GUARD_MAP50 = 3, 0.01
# Run gốc seed 3407 (đã có), dùng làm cặp đầu tiên trong báo cáo.
ORIGINAL = {"seed": 3407, "analysis": ROOT / "reports" / "edl" / "uncertainty_analysis_val_e1.json",
            "baseline": ROOT / "runs" / "baseline" / "yolo11n", "beta": ROOT / "runs" / "proposed" / "yolo11n_edl_beta"}


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def job_name(kind: str, seed: int) -> str:
    return f"{JOB_PREFIX[kind]}_seed{seed}"


def load_state() -> dict:
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"jobs": {}}


def save_state(state: dict) -> None:
    PROJECT.mkdir(parents=True, exist_ok=True)
    state["updated"] = now()
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, STATE)


def set_job(name: str, **changes) -> None:
    state = load_state()
    state["jobs"].setdefault(name, {}).update(changes, updated=now())
    save_state(state)


def read_rows(run: Path) -> list[dict]:
    path = run if run.suffix == ".csv" else run / "results.csv"  # thư mục run hoặc file results*.csv đã lưu
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        rows = [{k.strip(): v.strip() for k, v in r.items() if k and v} for r in csv.DictReader(f)]
    return [r for _, r in sorted({int(r["epoch"]): r for r in rows if r.get("epoch") and r.get(M95)}.items())]


def best_row(run: Path) -> dict | None:
    rows = read_rows(run)
    return max(rows, key=lambda r: float(r[M95])) if rows else None


def git_revision() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_uncommitted() -> list[str] | None:
    """File code đã sửa nhưng chưa commit (git_revision khi đó chưa phản ánh đúng code đã chạy)."""
    try:
        out = subprocess.check_output(["git", "status", "--porcelain", "--", "src", "configs"], cwd=ROOT, text=True,
                                      stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return None
    return [line[3:] for line in out.splitlines() if line.strip()]


def resumable(last: Path) -> bool | None:
    """True: chạy tiếp được; False: run đã xong; None: chưa có hoặc hỏng."""
    import torch

    if not last.is_file():
        return None
    try:
        ckpt = torch.load(last, map_location="cpu", weights_only=False)
    except Exception as exc:  # file ghi dở
        print(f"Checkpoint hỏng: {last} ({type(exc).__name__})")
        return None
    return ckpt.get("epoch", -1) >= 0 and ckpt.get("optimizer") is not None


def alive(pid) -> bool:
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


def guard(trainer) -> None:
    if trainer.epoch + 1 >= GUARD_EPOCH and float(trainer.metrics.get(M50, 0.0)) < GUARD_MAP50:
        raise RuntimeError(f"mAP@50 validation vẫn dưới {GUARD_MAP50} ở epoch {trainer.epoch + 1}: mô hình không học")


def run_job(kind: str, seed: int, device: str, overrides: dict) -> None:
    import torch
    import yaml
    from ultralytics import YOLO, __version__ as yolo_version

    from src.aux_bce import AuxBCEYOLO
    from src.edl_beta import BetaEDLYOLO

    name = job_name(kind, seed)
    run = PROJECT / name
    last = run / "weights" / "last.pt"
    status = resumable(last)
    if status is False or load_state()["jobs"].get(name, {}).get("status") == "hoàn thành":
        set_job(name, status="hoàn thành", run=str(run))
        return
    if status is None and read_rows(run):
        raise SystemExit(f"{name}: đã có epoch nhưng không đọc được checkpoint trong {last.parent}. Dừng để không train đè.")

    cfg = yaml.safe_load(CONFIGS[kind].read_text(encoding="utf-8"))
    edl_config = cfg.pop("edl", None)
    model_name = cfg.pop("model")
    cfg.update(data=str((ROOT / cfg["data"]).resolve()), project=str(PROJECT), name=name, seed=seed,
               exist_ok=True, save_period=-1, device=device, **overrides)
    cls = {"baseline": YOLO, "beta": BetaEDLYOLO, "aux": AuxBCEYOLO}[kind]
    model = cls(str(last)) if status else (cls(model_name) if kind == "baseline" else cls(model_name, edl_config=edl_config))
    model.add_callback("on_fit_epoch_end", guard)
    model.add_callback("on_model_save", lambda t: set_job(name, epochs_done=len(read_rows(run))))
    set_job(name, status="đang chạy", pid=os.getpid(), run=str(run), seed=seed, kind=kind, error=None)
    print(f"\n=== {name}: {'chạy tiếp từ ' + str(last) if status else 'bắt đầu'} ===", flush=True)
    meta = {"kind": kind, "seed": seed, "config_file": str(CONFIGS[kind].relative_to(ROOT)), "settings": cfg,
            "edl_config": edl_config, "git_revision": git_revision(), "git_uncommitted": git_uncommitted(), "ultralytics_version": yolo_version,
            "torch_version": torch.__version__, "cuda_version": torch.version.cuda, "python_version": platform.python_version(),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", "test_split_evaluated": False}
    try:
        model.train(resume=True) if status else model.train(**cfg)
    except KeyboardInterrupt:
        set_job(name, status="tạm dừng", pid=None)
        raise
    except BaseException as exc:
        set_job(name, status="lỗi", pid=None, error=f"{type(exc).__name__}: {exc}"[:300])
        raise
    run.mkdir(parents=True, exist_ok=True)
    (run / "seed_experiment_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    set_job(name, status="hoàn thành", pid=None, epochs_done=len(read_rows(run)))


def analyze(seed: int, device: str) -> Path | None:
    base = PROJECT / job_name("baseline", seed) / "weights" / "best.pt"
    beta = PROJECT / job_name("beta", seed) / "weights" / "best.pt"
    out = PROJECT / "analysis" / f"seed{seed}"
    if (out / "summary.json").is_file():
        return out / "summary.json"
    if not (base.is_file() and beta.is_file()):
        return None
    print(f"\n=== Phân tích validation seed {seed} ===", flush=True)
    subprocess.run([sys.executable, str(ROOT / "src" / "analyze_uncertainty.py"), "--baseline", str(base), "--edl", "",
                    "--edl-beta", str(beta), "--device", device, "--out", str(out)], check=True)
    return out / "summary.json"


def fpr(summary: dict, model: str, target: float) -> float | None:
    res = summary["models"].get(model, {}).get("alarm", {}).get("confidence", {}).get(f"recall>={target}")
    return None if res is None else res["fpr"]


def write_report(seeds: list[int]) -> None:
    state = load_state()
    lines = ["# Báo cáo E1b: lặp lại baseline và E1 với seed khác", "", f"- Cập nhật: {now()}", "",
             "## Tiến độ", "", "| Run | Trạng thái | Epoch | Tốt nhất (epoch) | mAP@50 | mAP@50:95 |", "|---|---|---:|---:|---:|---:|"]
    for seed in seeds:
        for kind in ("baseline", "beta"):
            name = job_name(kind, seed)
            job = state["jobs"].get(name, {})
            run = PROJECT / name
            best = best_row(run)
            cells = [best["epoch"], f"{float(best[M50]):.4f}", f"{float(best[M95]):.4f}"] if best else ["–"] * 3
            lines.append(f"| {name} | {job.get('status', 'chờ')} | {len(read_rows(run))} | " + " | ".join(cells) + " |")
            if job.get("error"):
                lines.append(f"|  | lỗi: `{job['error']}` |  |  |  |  |")

    pairs = []
    if ORIGINAL["analysis"].is_file():
        pairs.append((ORIGINAL["seed"], json.loads(ORIGINAL["analysis"].read_text(encoding="utf-8")),
                      best_row(ORIGINAL["baseline"]), best_row(ORIGINAL["beta"])))
    for seed in seeds:
        path = PROJECT / "analysis" / f"seed{seed}" / "summary.json"
        if path.is_file():
            pairs.append((seed, json.loads(path.read_text(encoding="utf-8")),
                          best_row(PROJECT / job_name("baseline", seed)), best_row(PROJECT / job_name("beta", seed))))

    lines += ["", "## So sánh trên validation (chỉ dùng confidence)", "",
              "| Seed | mAP@50:95 baseline | mAP@50:95 E1 | FPR baseline @R0,8 | FPR E1 @R0,8 | FPR baseline @R0,9 | FPR E1 @R0,9 |",
              "|---:|---:|---:|---:|---:|---:|---:|"]
    verdicts = []
    for seed, summary, b, e in pairs:
        key_b = "baseline"
        key_e = "edl_beta"
        vals = [fpr(summary, k, t) for t in (0.8, 0.9) for k in (key_b, key_e)]
        f = lambda v: "–" if v is None else f"{v:.3f}"  # noqa: E731
        m = lambda r: "–" if r is None else f"{float(r[M95]):.4f}"  # noqa: E731
        lines.append(f"| {seed} | {m(b)} | {m(e)} | {f(vals[0])} | {f(vals[1])} | {f(vals[2])} | {f(vals[3])} |")
        if None not in vals:
            verdicts.append(vals[1] < vals[0] and vals[3] < vals[2])
    lines += ["", "## Kết luận theo tiêu chí đặt trước", ""]
    if len(verdicts) < len(seeds) + 1:
        lines.append(f"Chưa đủ dữ liệu: mới có {len(verdicts)}/{len(seeds) + 1} cặp seed.")
    elif all(verdicts):
        lines.append("**Đạt:** ở mọi seed, E1 có báo động giả thấp hơn baseline cùng seed ở cả recall 0,8 và 0,9.")
    else:
        lines.append("**Không đạt:** ít nhất một seed E1 không thấp hơn baseline. Không giữ kết luận E1 giảm báo động giả.")
    lines += ["", "Số liệu là validation; tập test chưa được dùng. Kết quả chi tiết: `runs/seeds/analysis/seed*/summary.json`.", ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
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

    running = [n for n, j in load_state()["jobs"].items() if j.get("status") == "đang chạy" and alive(j.get("pid"))]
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
            for kind in ("baseline", "beta"):
                run_job(kind, seed, device, overrides)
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
