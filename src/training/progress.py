"""Training progress, checkpoint recovery and process checks for both runners."""
from __future__ import annotations

import csv
import ctypes
import json
import os
import shutil
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from src.paths import ROOT, RUNS

M50, M95 = "metrics/mAP50(B)", "metrics/mAP50-95(B)"


def prepare_runner() -> None:
    os.chdir(ROOT)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(RUNS / ".ultralytics"))
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def load_state(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_state(path: Path, **changes) -> dict:
    state = {**load_state(path), **changes, "updated": now()}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)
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


def usable(path: Path) -> bool | None:
    """True: chạy tiếp được; False: đã train xong; None: thiếu hoặc hỏng."""
    if not path.is_file():
        return None
    import torch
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


def backup_checkpoint(last: Path) -> None:
    tmp = last.with_name("last_safe.tmp")
    shutil.copy2(last, tmp)
    os.replace(tmp, last.with_name("last_safe.pt"))


@contextmanager
def track_training(state_path: Path, write_report):
    """Keep resume state and the progress report consistent on interruption."""
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    try:
        yield
        save_state(state_path, status="hoàn thành", pid=None)
    except KeyboardInterrupt:
        save_state(state_path, status="tạm dừng", pid=None)
        print("\nĐã tạm dừng. Chạy lại để tiếp tục.")
    except BaseException as exc:
        save_state(state_path, status="lỗi", pid=None, error=f"{type(exc).__name__}: {exc}"[:300])
        raise
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        write_report()
