"""One E8e pilot. Run on the team's GPU with python -m src.run_e8e."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/e8e"
TRAIN = OUT / "train"
BEST = TRAIN / "weights/best.pt"
LAST = TRAIN / "weights/last.pt"
EPOCHS = 20
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs/.ultralytics"))
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("PYTHONUTF8", "1")


def preflight():
    import torch
    import ultralytics
    from src.alert_data import BASELINE, sha256
    from src.ensemble_transfer import check_inputs
    from src.mc_dropout import RATE, insert_dropout, sample_head
    from src.mc_predictions import candidates
    from src.ensemble import load_member
    from src.evaluate_risk import validation

    if ultralytics.__version__ != "8.4.239":
        raise RuntimeError("Install configs/requirements-e8b.txt in the E8b CUDA environment")
    if not torch.cuda.is_available():
        raise RuntimeError("Run E8e on the CUDA host")
    check_inputs()
    names, cats, groups = validation()
    if (len(names), int((cats != "background").sum()), len(set(groups))) != (3274, 1942, 2090):
        raise ValueError("Validation does not match the E8 reference population")
    # Catch head/API incompatibilities before the first epoch on the remote GPU.
    model = load_member(BASELINE, 3407, "cuda:0")
    head = model.model[-1]
    with torch.inference_mode():
        x = torch.rand(1, 3, 320, 320, device="cuda:0")
        before = model(x)[0]
        insert_dropout(head)
        after, raw = model(x)
        torch.testing.assert_close(before, after)
        draws = sample_head(head, raw["feats"], 5)
        if not torch.isfinite(draws).all() or torch.equal(draws[0], draws[1]):
            raise RuntimeError("Failed MC-Dropout preflight")
        candidates(draws, (320, 320, 0, 0))
    return dict(baseline_sha256=sha256(BASELINE), seed=3407, epochs=EPOCHS, dropout=RATE,
                device=torch.cuda.get_device_name(0), torch=torch.__version__,
                ultralytics=ultralytics.__version__)


def fine_tune(workers):
    from ultralytics import YOLO
    from src.alert_data import BASELINE
    from src.mc_dropout import DropoutTrainer, switches

    if LAST.exists():
        model = YOLO(str(LAST))
        switches(model.model.model[-1])
        ckpt = model.ckpt
        if ckpt["train_args"]["epochs"] != EPOCHS or ckpt["train_args"]["seed"] != 3407:
            raise ValueError("Unexpected E8e training settings")
        if ckpt["epoch"] < 0 or ckpt["epoch"] + 1 == EPOCHS:
            if not BEST.is_file():
                raise FileNotFoundError(BEST)
            return
        if ckpt.get("optimizer") is None:
            raise RuntimeError("Cannot resume checkpoint without optimizer. Refusing to start over.")
        model.train(trainer=DropoutTrainer, resume=True, workers=workers)
    else:
        if (TRAIN / "results.csv").exists() or BEST.exists():
            raise RuntimeError("Missing last.pt for existing run. Refusing to start over.")
        model = YOLO(str(BASELINE))
        model.train(trainer=DropoutTrainer, data=str(ROOT / "data.yaml"), project=str(OUT),
                    name="train", exist_ok=True, device=0, imgsz=640, batch=11, workers=workers,
                    seed=3407, deterministic=True, epochs=EPOCHS, patience=EPOCHS, amp=True,
                    optimizer="SGD", lr0=.001, lrf=.1, warmup_epochs=1, warmup_bias_lr=0.,
                    close_mosaic=5, save=True, save_period=-1, plots=False)
    if Path(model.trainer.best).resolve() != BEST or not BEST.is_file():
        raise RuntimeError("Unexpected checkpoint location")


def evaluate(settings):
    import numpy as np
    from src.alert_data import BASELINE, sha256
    from src.evaluate_risk import validation
    from src.mc_predictions import collect
    from src.mc_report import package, summarize

    names, cats, groups = validation()
    cache = OUT / "predictions.npz"
    digest = sha256(BEST)
    if not cache.exists():
        data, timing = collect(BASELINE, BEST, names, "cuda:0")
        temp = cache.with_suffix(".tmp.npz")
        np.savez_compressed(temp, names=names, digest=digest, timing=json.dumps(timing), **data)
        temp.replace(cache)
    with np.load(cache, allow_pickle=False) as f:
        if list(f["names"]) != names or str(f["digest"]) != digest:
            raise ValueError("Cached E8e predictions differ from validation or best.pt")
        timing = json.loads(str(f["timing"]))
        report = summarize({k: f[k] for k in timing}, timing, names, cats, groups, OUT)
    report["settings"] = settings
    path = package(OUT, BEST, report)
    print(report["decision"], flush=True)
    print(f"Return this file: {path}", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="Verify inputs and CUDA without training")
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--train-worker", action="store_true", help=argparse.SUPPRESS)
    args = cli.parse_args()
    os.chdir(ROOT)
    dest = OUT / "E8e_results.zip"
    if dest.exists():
        print(f"Already completed. Return this file: {dest}")
        return
    if args.train_worker:
        fine_tune(args.workers)
        return
    import psutil
    state = OUT / "state.json"
    previous = json.loads(state.read_text(encoding="utf-8")) if state.exists() else {}
    if previous.get("pid") and psutil.pid_exists(previous["pid"]):
        if psutil.Process(previous["pid"]).create_time() == previous["start"]:
            cli.error("E8e is already running")
    settings = preflight()
    print(settings, flush=True)
    if args.check:
        return
    if previous and previous["settings"]["baseline_sha256"] != settings["baseline_sha256"]:
        cli.error("Baseline changed since the start of E8e")
    OUT.mkdir(parents=True, exist_ok=True)
    process = psutil.Process()

    def status(stage):
        info = dict(settings=settings, stage=stage, pid=process.pid, start=process.create_time())
        state.write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(stage, flush=True)

    if not (OUT / "trained.json").exists():
        import torch
        torch.cuda.empty_cache()
        status("Fine-tuning one MC-Dropout model")
        subprocess.run([sys.executable, "-u", "-m", "src.run_e8e", "--train-worker",
                        "--workers", str(args.workers)], check=True)
        (OUT / "trained.json").write_text(json.dumps(settings), encoding="utf-8")
    status("Validation only")
    evaluate(settings)
    status("Complete")


if __name__ == "__main__":
    main()
