"""Small preflight checks and a single return archive for the E8b GPU host."""
import json
import shutil
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from src.alert_data import sha256
from src.train_ensemble import ROOT, RUN, SEEDS, checkpoint

REPORT = ROOT / "reports/e8b/validation"
FILES = ("README.md", "metrics.json", "alerts.csv", "A_boxes.csv", "ensemble_boxes.csv")
ARTIFACTS = ("weights/best.pt", "results.csv", "args.yaml", "complete.json")


def install_inputs():
    """Only copy the three expected inputs from the user's local archive."""
    inputs = (ROOT / "yolo11n.pt", checkpoint(3407), ROOT / "reports/eda/train_phash.json")
    source = ROOT / "E8b_inputs.zip"
    if not source.is_file():
        for path in inputs:
            if not path.is_file():
                raise FileNotFoundError(f"Missing {path}. Copy E8b_inputs.zip to {ROOT}.")
        return
    with ZipFile(source) as archive:
        for path in inputs:
            data = archive.read(path.relative_to(ROOT).as_posix())
            if path.exists():
                current = path.read_bytes()
                if current == data or (path.suffix == ".json" and json.loads(current) == json.loads(data)):
                    continue
                raise FileExistsError(f"Local file differs from E8b_inputs.zip: {path}. Use a fresh clone.")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as target:
                target.write(data)


def check_inputs():
    from src.analyze_uncertainty import SUFFIXES
    from src.ensemble import load_member
    from src.evaluate_risk import EDA

    install_inputs()
    load_member(checkpoint(3407), 3407, "cpu")
    manifest = json.loads((EDA / "validation_split.json").read_text(encoding="utf-8"))
    val = set(manifest["validation_images"])
    all_names = set(json.loads((EDA / "train_phash.json").read_text(encoding="utf-8")))
    for split, expected in (("train", all_names - val), ("val", val)):
        folder = ROOT / "data" / split
        names = {p.name for p in (folder / "images").iterdir() if p.suffix.lower() in SUFFIXES}
        labels = {p.stem for p in (folder / "labels").glob("*.txt")}
        if names != expected or {Path(name).stem for name in names} - labels:
            raise ValueError(f"Expected the original D-Fire split and labels in {folder}")
        print(f"{split}: {len(names)} images")


def reuse_seed(seed):
    """Only accept finished standard E1b runs matching the baseline protocol."""
    import torch
    from src.ensemble import load_member

    old = ROOT / f"runs/seeds/yolo11n_seed{seed}"
    dest = checkpoint(seed).parents[1]
    if dest.exists() or not all((old / f).is_file() for f in ARTIFACTS[:3]):
        return False
    path = old / "weights/best.pt"
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    args = ckpt["train_args"]
    required = dict(seed=seed, batch=11, epochs=100, imgsz=640, patience=10,
                    deterministic=True, fraction=1., pretrained=True, optimizer="MuSGD")
    if (ckpt.get("epoch") != -1 or ckpt.get("version") != "8.4.239"
            or any(args.get(k) != value for k, value in required.items())):
        print(f"Seed {seed}: E1b checkpoint incomplete or different settings. Training separately.")
        return False
    load_member(path, seed, "cpu")
    (dest / "weights").mkdir(parents=True)
    for name in ARTIFACTS[:3]:
        shutil.copy2(old / name, dest / name)
    (dest / "complete.json").write_text(json.dumps(dict(
        seed=seed, source=old.relative_to(ROOT).as_posix(), batch=11, sha256=sha256(path)
    ), indent=2), encoding="utf-8")
    print(f"Reused completed E1b baseline seed {seed}")
    return True


def package_results():
    """Exclude data, intermediate checkpoints, local environments and unrelated runs."""
    info = json.loads((REPORT / "metrics.json").read_text(encoding="utf-8"))
    if info["checkpoint_sha256"] != [sha256(checkpoint(seed)) for seed in SEEDS]:
        raise ValueError("Evaluation and checkpoint hashes do not match")
    files = [REPORT / name for name in FILES]
    for seed in SEEDS[1:]:
        files.extend(checkpoint(seed).parents[1] / name for name in ARTIFACTS)
    dest = RUN / "E8b_results.zip"
    temp = dest.with_suffix(".tmp")
    with ZipFile(temp, "w", ZIP_STORED) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
    with ZipFile(temp) as archive:
        if archive.testzip() is not None:
            raise ValueError("E8b archive verification failed")
    temp.replace(dest)
    print(f"Return this file: {dest}", flush=True)
