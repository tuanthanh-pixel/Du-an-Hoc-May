"""Project paths shared by the demo, evaluation and report commands."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
BASELINE_WEIGHTS = RUNS / "baseline/baseline_yolo11n_ket_qua/best.pt"
BETA_WEIGHTS = RUNS / "proposed/yolo11n_edl_beta/weights/best.pt"


def baseline_checkpoint(runs=RUNS):
    """Use the recorded baseline or the normal Ultralytics training output."""
    baseline = runs / BASELINE_WEIGHTS.relative_to(RUNS)
    if baseline.is_file():
        return baseline
    return runs / "baseline/yolo11n/weights/best.pt"


def beta_checkpoint(runs=RUNS):
    """For analysis only, prefer a completed training run over the demo path."""
    state = runs / "training_state_edl_beta.json"
    if state.is_file():
        record = json.loads(state.read_text(encoding="utf-8-sig"))
        if record.get("status") == "hoàn thành" and record.get("run"):
            trained = runs.parent / record["run"] / "weights/best.pt"
            if trained.is_file():
                return trained
    return runs / BETA_WEIGHTS.relative_to(RUNS)
