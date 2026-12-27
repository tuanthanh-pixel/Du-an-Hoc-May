"""Build a label-blind final split without moving or modifying D-Fire images."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.risk.evaluate_risk import EDA, ROOT
from src.data_tools.split_validation import make_groups


def independent_groups(known, test):
    """Exclude entire components touching train or validation, including indirect links."""
    names = sorted(test)
    values = [int(h, 16) for h in known.values()] + [int(test[n], 16) for n in names]
    clusters, _ = make_groups(values)
    seen = set(clusters[:len(known)])
    groups = np.asarray(clusters[len(known):])
    keep = np.array([g not in seen for g in groups])
    _, ids = np.unique(groups[keep], return_inverse=True)
    return pd.DataFrame({"image": np.asarray(names)[keep], "group": ids})


def build():
    known = json.loads((EDA / "train_phash.json").read_text(encoding="utf-8"))
    test = json.loads((EDA / "test_phash.json").read_text(encoding="utf-8"))

    def filenames(part):
        return {p.name for p in (ROOT / "data" / part / "images").iterdir() if p.is_file()}

    train, val = filenames("train"), filenames("val")
    if train & val or set(known) != train | val or set(test) != filenames("test"):
        raise ValueError("pHash cache does not match the local D-Fire split")
    if set(test) & set(known):
        raise ValueError("Duplicate image names across test and development splits")
    return independent_groups(known, test)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT / "runs/e8/clean.csv")
    args = cli.parse_args()
    manifest = build()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.out, mode="x", index=False)
    print(len(manifest), "images,", manifest.group.nunique(), "groups")
