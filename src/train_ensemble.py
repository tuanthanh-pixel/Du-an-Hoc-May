"""E8b. Train independent standard YOLO11n seeds, then run validation once."""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/e8b"
SEEDS = (3407, 0, 1)


def checkpoint(seed):
    if seed == 3407:
        from src.alert_data import BASELINE
        return BASELINE
    return RUN / f"seed{seed}/weights/best.pt"


def active(info):
    import psutil
    try:
        return psutil.Process(info["pid"]).create_time() == info["started"]
    except psutil.NoSuchProcess:
        return False


def progress(state):
    if not state.exists():
        print("No E8b runner state")
        return
    info = json.loads(state.read_text(encoding="utf-8"))
    running = active(info)
    print(f"{info['stage']} | PID {info['pid']} | active={running}")
    for seed in SEEDS[1:]:
        directory = checkpoint(seed).parents[1]
        results = directory / "results.csv"
        if results.exists():
            with results.open(encoding="utf-8") as file:
                rows = list(csv.DictReader(file, skipinitialspace=True))
            if rows:
                print(f"Seed {seed} | {len(rows)} epochs | latest mAP50-95 "
                      f"{rows[-1].get('metrics/mAP50-95(B)')} | "
                      f"finished={(directory / 'complete.json').exists()}")
    logs = sorted(RUN.glob("train-*.log"), key=lambda p: p.stat().st_mtime)
    if logs and running:
        with logs[-1].open("rb") as file:
            file.seek(max(0, logs[-1].stat().st_size - 4096))
            lines = file.read().decode("utf-8", errors="replace").splitlines()
            if lines:
                print(re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", lines[-1]).encode("ascii", "ignore").decode())


def train(seed, workers):
    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for full E8b training")
    directory = checkpoint(seed).parents[1]
    last = directory / "weights/last.pt"
    if last.exists():
        model = YOLO(str(last))
        if model.ckpt["train_args"]["seed"] != seed or model.ckpt["epoch"] < 0:
            raise ValueError(f"Check interrupted or finished run in {directory}")
        model.train(resume=True, workers=workers)
    else:
        if (directory / "results.csv").exists() or checkpoint(seed).exists():
            raise FileExistsError(f"No resumable checkpoint in {directory}")
        config = yaml.safe_load((ROOT / "configs/baseline_train.yaml").read_text(encoding="utf-8"))
        model = YOLO(config.pop("model"))
        # Use the effective AutoBatch size recorded in the original 3407 checkpoint.
        config.update(seed=seed, batch=11, workers=workers, device=0, project=str(RUN),
                      name=directory.name, exist_ok=True, data=str(ROOT / "data.yaml"))
        model.train(**config)
    if Path(model.trainer.best).resolve() != checkpoint(seed) or not checkpoint(seed).is_file():
        raise RuntimeError("Unexpected checkpoint location")
    (directory / "complete.json").write_text(json.dumps({
        "seed": seed, "device": torch.cuda.get_device_name(0),
        "batch": model.trainer.batch_size, "torch": torch.__version__
    }, indent=2), encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--status", action="store_true")
    cli.add_argument("--check", action="store_true", help="Check D-Fire, weights and CUDA without training")
    cli.add_argument("--pack", action="store_true", help="Rebuild the return ZIP without training")
    cli.add_argument("--seed", type=int, choices=SEEDS[1:])
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    state = RUN / "runner.json"
    if args.status:
        progress(state)
        return
    os.chdir(ROOT)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs/.ultralytics"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("PYTHONUTF8", "1")
    from src.ensemble_transfer import REPORT, check_inputs, package_results, reuse_seed
    if args.pack:
        package_results()
        return
    if args.check:
        import torch
        check_inputs()
        if not torch.cuda.is_available():
            cli.error("Install a CUDA-enabled PyTorch build on the GPU host")
        print(torch.__version__, torch.cuda.get_device_name(0))
        return
    if args.seed is not None:
        train(args.seed, args.workers)
        return
    RUN.mkdir(parents=True, exist_ok=True)
    # Distinguish an active runner from a stale PID after interruption.
    import psutil
    if state.exists():
        old = json.loads(state.read_text(encoding="utf-8"))
        if active(old):
            cli.error("E8b runner is already active")
    if (REPORT / "metrics.json").exists():
        package_results()
        return
    check_inputs()
    import torch
    if not torch.cuda.is_available():
        cli.error("Run E8b on the CUDA host")
    proc = psutil.Process()

    def status(stage):
        state.write_text(json.dumps(dict(stage=stage, pid=proc.pid, started=proc.create_time())),
                         encoding="utf-8")
        print(stage, flush=True)

    try:
        for seed in SEEDS[1:]:
            if reuse_seed(seed):
                continue
            if not (checkpoint(seed).parents[1] / "complete.json").exists():
                status(f"training seed {seed}")
                subprocess.run([sys.executable, "-u", "-m", "src.train_ensemble",
                                "--seed", str(seed), "--workers", str(args.workers)], check=True)
        status("validation")
        subprocess.run([sys.executable, "-u", "-m", "src.evaluate_ensemble",
                        "--device", "cuda:0"], check=True)
        package_results()
        status("complete")
    except BaseException:
        status("interrupted or failed")
        raise


if __name__ == "__main__":
    main()
