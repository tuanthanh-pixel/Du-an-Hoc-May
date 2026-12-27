"""Prepare a fixed FP32 detector and a portable E11c validation sample."""
import argparse
import csv
import hashlib
import json
import os
import random
from pathlib import Path
from zipfile import ZipFile

from src.risk.alert_risk import ROOT, WEIGHTS, load_detector
from src.runtime import check_weights, load_config

RUN = ROOT / "runs/e11c"
MODEL = "e1_beta.onnx"
INPUTS = "E11c_inputs.zip"
SEED = 3407
CHANNELS = ["cx", "cy", "width", "height", "conf_smoke", "conf_fire",
            "u_smoke", "u_fire", "p_smoke", "p_fire"]
DEMOS = ("AoF04430.jpg", "AoF02878.jpg", "AoF04442.jpg", "AoF05949.jpg")
CATEGORIES = ("background", "smoke", "fire", "both")
COUNT = 32


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def select_images(rows, threshold):
    """One representative per pHash group. Include demo and boundary cases."""
    by_name = {row["image"]: row for row in rows}
    selected, groups = [], set()

    def take(row, reason):
        if row["group"] in groups:
            return False
        groups.add(row["group"])
        selected.append({k: row[k] for k in ("image", "category", "group")} | {"reason": reason})
        return True

    for name in DEMOS:
        take(by_name[name], "demo")
    rng = random.Random(SEED)
    for category in CATEGORIES:
        pool = [r for r in rows if r["category"] == category]
        pool.sort(key=lambda r: abs(float(r["e8_score"]) - threshold))
        boundary = 0
        for row in pool:
            if take(row, "boundary"):
                boundary += 1
            if boundary == 8:
                break
        rng.shuffle(pool)
        missing = COUNT - sum(r["category"] == category for r in selected)
        for row in pool:
            if not missing:
                break
            missing -= int(take(row, "random"))
        if missing or boundary != 8:
            raise ValueError(f"Not enough distinct validation groups for {category}")
    return selected


def export_model(path):
    import onnx
    import torch

    class DenseBeta(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.detector = load_detector(WEIGHTS)

        def forward(self, images):
            return self.detector(images)[0]

    torch.set_num_threads(1)
    wrapper = DenseBeta().eval()
    sample = torch.zeros(1, 3, 640, 640)
    # Populate the fixed stride/anchor cache outside the tracer.
    with torch.no_grad():
        if wrapper(sample).shape != (1, 10, 8400):
            raise ValueError("Unexpected Beta head")
        torch.onnx.export(wrapper, sample, str(path), dynamo=False, opset_version=17,
                          input_names=["images"], output_names=["predictions"])
    graph = onnx.load(path, load_external_data=False)
    if any(t.data_location == onnx.TensorProto.EXTERNAL for t in graph.graph.initializer):
        raise ValueError("Expected a self-contained ONNX file")
    onnx.checker.check_model(graph)
    if path.stat().st_size > 25 * 1024**2:
        raise ValueError("Model exceeds 25 MiB")


def prepare(out):
    os.environ.setdefault("YOLO_OFFLINE", "true")
    check_weights(WEIGHTS)
    configs = {name: load_config(name) for name in ("e8", "e7b")}
    if configs["e7b"]["method"] != "joint_u":
        raise ValueError("This export does not include neck features")
    with (ROOT / "reports/e8/validation.csv").open(encoding="utf-8-sig", newline="") as src:
        images = select_images(list(csv.DictReader(src)), configs["e8"]["thresholds"]["0.9"])
    out.mkdir(parents=True, exist_ok=False)
    path = out / MODEL
    export_model(path)
    manifest = {"model_sha256": sha256(path.read_bytes()), "model_bytes": path.stat().st_size,
                "channels": CHANNELS, "opset": 17, "seed": SEED, "split": "val", "images": images}
    with ZipFile(out / INPUTS, "x") as package:
        package.write(path, MODEL)
        package.write(WEIGHTS, "best.pt")
        for name, config in configs.items():
            package.writestr(name + ".json", json.dumps(config))
        for row in images:
            name = row["image"]
            if Path(name).name != name or Path(name).suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                raise ValueError(name)
            data = (ROOT / "data/val/images" / name).read_bytes()
            row["sha256"] = sha256(data)
            package.writestr("images/" + name, data)
        metadata = json.dumps(manifest, indent=2)
        package.writestr("manifest.json", metadata)
        (out / "manifest.json").write_text(metadata, encoding="utf-8")
    print(f"{path} ({path.stat().st_size} bytes)")
    print(f"Send to teammate: {out / INPUTS}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RUN)
    prepare(parser.parse_args().out)


if __name__ == "__main__":
    main()
