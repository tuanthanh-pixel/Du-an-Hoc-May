# Repository Guidelines

## Project Structure

- Use `src/training/` for YOLO11n training, `src/evaluation/` for detector metrics, and `src/inference.py` for shared prediction code. Keep `src/edl_beta.py` and `src/edl_model.py` at their existing paths for checkpoint compatibility.
- Use `src/data_tools/` for D-Fire preparation, `src/risk/` for image and box risk calibration, and `src/web/` for the browser app.
- Use `src/video/` for video evaluation, `src/deployment/` for local serving and ONNX builds, and `src/reporting/` for metrics and figures. Older commands delegate through `src/legacy_cli/`.
- `configs/` holds training YAML files. Root `data.yaml` defines the D-Fire splits and class IDs (`0=smoke`, `1=fire`).
- `tests/` contains automated tests. Use `docs/` for research decisions and `reports/` for reproducible results. Keep datasets, checkpoints, and intermediate runs local under `data/` and `runs/`.

## Development Commands

Run Python from the repository root. No build step is required. Use an environment with PyTorch, Ultralytics, OpenCV, PyYAML, NumPy, pandas, SciPy, scikit-learn, and Matplotlib.

- `python -m src.reporting.generate_report` (alias `python -m src.run_e15`) checks frozen results and generates report tables and plots.
- `python -m src.training.train_baseline` trains the baseline using `configs/baseline_train.yaml` and local D-Fire data.
- `python -m src.risk.alert_risk --image data/val/images/AoF04430.jpg` prints the alert decision and box risks. It requires `runs/proposed/yolo11n_edl_beta/weights/best.pt`.
- `python -m src.risk.evaluate_risk --out runs/e6` evaluates E6 using the cached E1 detection CSV. Choose a fresh output directory. See `reports/model/e6/README.md` for CSV generation.

## Coding Style

Use four spaces, `snake_case` for modules and functions, `PascalCase` for classes, and `UPPER_CASE` for constants. Use `pathlib.Path` and explicit UTF-8 for text files. Keep Ultralytics extensions in `src/`. No repository-wide formatter or linter is configured.

## Testing Guidelines

Run `python -m unittest discover -s tests -v`. Put `test_*.py` files in the matching package under `tests/`. Use `test_*` methods on `unittest.TestCase` subclasses. In PowerShell, set `$env:RUN_EDL_INTEGRATION = "1"` to include model integration tests. No numeric coverage minimum is configured.

Run `node --test "tests/web/test_*.*js"` with Node 24 after installing `src/web/browser/` dependencies. Use simulated Telegram responses.

Keep near-duplicate pHash groups together. Select thresholds on calibration data and reserve the official test split for final evaluation. Report achieved recall alongside false alarm rates.

## Commits and Pull Requests

Follow the short, imperative English subjects in Git history, such as `Add E1b seed replication runner`. In pull requests, summarize the change, link related issues, and list commands run and skipped tests. For experiments, include the seed, split, configuration, and relevant report paths.
