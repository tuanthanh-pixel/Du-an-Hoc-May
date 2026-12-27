"""Create a group-aware validation split from data/train.

Groups connect training images whose 64-bit pHash Hamming distance is <= 8.
The validation fold targets 18.75% of official train (15% of the full dataset
when the existing 20% official test is preserved). Run once:
    python src/data_tools/split_validation.py --apply
Without --apply, the script only prints the proposed split.
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
CACHE = ROOT / "reports" / "eda" / "train_phash.json"
SEED = 3407
TARGET_VAL_RATIO = 0.1875
MAX_HAMMING = 8


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def image_phash(path: Path) -> int:
    """Load OpenCV only when the cached image hashes are unavailable."""
    import cv2

    if not hasattr(cv2, "img_hash"):
        raise RuntimeError("pHash needs the separate environment in requirements/phash.txt")
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    return int.from_bytes(cv2.img_hash.pHash(image).tobytes(), "big")


def load_hashes(paths: list[Path]) -> list[int]:
    if CACHE.exists():
        try:
            cached = json.loads(CACHE.read_text(encoding="utf-8"))
            if set(cached) == {p.name for p in paths}:
                return [int(cached[p.name], 16) for p in paths]
        except (OSError, ValueError, TypeError):
            pass
    result = [image_phash(path) for path in paths]
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps({p.name: f"{h:016x}" for p, h in zip(paths, result)}, indent=2), encoding="utf-8")
    return result


def make_groups(hashes: list[int]) -> tuple[list[int], int]:
    """Find all pHash pairs within 8 bits using nine exact-match bands."""
    uf = UnionFind(len(hashes))
    # The 64-bit word is split into 9 disjoint chunks (seven/eight bits).
    widths = [8, 7, 7, 7, 7, 7, 7, 7, 7]
    bands, offset = [], 0
    for width in widths:
        bands.append((offset, width))
        offset += width
    buckets_per_band: list[dict[int, list[int]]] = []
    for offset, width in bands:
        mask = (1 << width) - 1
        buckets: dict[int, list[int]] = defaultdict(list)
        shift = 64 - offset - width
        for i, value in enumerate(hashes):
            buckets[(value >> shift) & mask].append(i)
        buckets_per_band.append(buckets)
    near_pairs = set()
    for buckets in buckets_per_band:
        for members in buckets.values():
            if len(members) < 2:
                continue
            for pos, a in enumerate(members[:-1]):
                for b in members[pos + 1:]:
                    pair = (a, b) if a < b else (b, a)
                    if (hashes[a] ^ hashes[b]).bit_count() <= MAX_HAMMING:
                        near_pairs.add(pair)
                        uf.union(a, b)
    roots = [uf.find(i) for i in range(len(hashes))]
    remap = {root: i for i, root in enumerate(sorted(set(roots)))}
    return [remap[root] for root in roots], sum(1 for a, b in near_pairs if (hashes[a] ^ hashes[b]).bit_count() <= MAX_HAMMING)


def image_category(label_path: Path) -> str:
    classes = set()
    if label_path.exists():
        for row in label_path.read_text(encoding="utf-8-sig").splitlines():
            fields = row.split()
            if len(fields) == 5:
                classes.add(int(fields[0]))
    return "both" if classes == {0, 1} else "smoke" if classes == {0} else "fire" if classes == {1} else "background"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Move selected validation images and labels to data/val.")
    args = parser.parse_args()
    train_images = DATA / "train" / "images"
    train_labels = DATA / "train" / "labels"
    val_images, val_labels = DATA / "val" / "images", DATA / "val" / "labels"
    if not train_images.is_dir() or not train_labels.is_dir():
        raise SystemExit("Expected data/train/images and data/train/labels.")
    if (DATA / "val").exists():
        raise SystemExit("data/val already exists; refusing to overwrite it.")
    images = sorted(p for p in train_images.iterdir() if p.is_file())
    if not images:
        raise SystemExit("No training images found.")
    missing = [p.name for p in images if not (train_labels / f"{p.stem}.txt").is_file()]
    if missing:
        raise SystemExit(f"Missing labels for {len(missing)} images; run EDA first.")
    hashes = load_hashes(images)
    group_ids, near_pairs = make_groups(hashes)
    categories = [image_category(train_labels / f"{p.stem}.txt") for p in images]
    dummy_x = np.zeros((len(images), 1), dtype=np.uint8)
    candidates = []
    for seed in range(SEED, SEED + 20):
        folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (_, val_idx) in enumerate(folds.split(dummy_x, categories, groups=group_ids)):
            candidate_counts = {name: sum(categories[i] == name for i in val_idx) for name in ("background", "smoke", "fire", "both")}
            size_error = abs(len(val_idx) / len(images) - TARGET_VAL_RATIO)
            mix_error = sum((candidate_counts[name] / len(val_idx) - categories.count(name) / len(categories)) ** 2 for name in candidate_counts)
            candidates.append((size_error + mix_error, seed, fold, val_idx))
    _, selected_seed, selected_fold, val_indices = min(candidates, key=lambda row: (row[0], row[1], row[2]))
    val_names = {images[i].name for i in val_indices}
    train_names = {p.name for p in images} - val_names
    val_group_ids = {group_ids[i] for i in val_indices}
    assert not any(group_ids[i] in val_group_ids for i, p in enumerate(images) if p.name in train_names)
    distribution = {name: sum(categories[i] == name for i in val_indices) for name in ("background", "smoke", "fire", "both")}
    print(f"Current train images: {len(images)}; proposed train: {len(train_names)}; validation: {len(val_names)} ({len(val_names)/len(images):.1%})")
    print(f"pHash groups (Hamming <= {MAX_HAMMING}): {len(set(group_ids))}; near-duplicate pairs: {near_pairs}; validation class mix: {distribution}")
    print(f"Chosen fold {selected_fold + 1}/5 by validation-size and class-mix balance (seed {selected_seed}).")
    if not args.apply:
        print("Dry run only. Add --apply to move validation files.")
        return

    val_images.mkdir(parents=True)
    val_labels.mkdir(parents=True)
    for name in sorted(val_names):
        src_image, src_label = train_images / name, train_labels / f"{Path(name).stem}.txt"
        dst_image, dst_label = val_images / name, val_labels / src_label.name
        shutil.move(str(src_image), str(dst_image))
        shutil.move(str(src_label), str(dst_label))
    # Store a compact manifest with membership and reproducibility parameters.
    manifest = {
        "seed": selected_seed, "algorithm": "StratifiedGroupKFold(5); select best size/class mix across 20 seeds; groups are transitive pHash clusters",
        "phash": "OpenCV pHash, 64-bit, connected when Hamming distance <= 8",
        "selected_fold": selected_fold, "train_count": len(train_names), "validation_count": len(val_names),
        "validation_ratio_of_original_train": len(val_names) / len(images),
        "test_split": "Official test folder preserved unchanged.",
        "near_duplicate_pairs_grouped": near_pairs, "validation_category_counts": distribution,
        "validation_images": sorted(val_names),
        "limitation": "No video/source IDs are present. This blocks exact source-level certification; the split guarantees no pHash-connected group crosses train/validation.",
    }
    manifest_path = ROOT / "reports" / "eda" / "validation_split.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    yaml_path = ROOT / "data.yaml"
    yaml_path.write_text(
        "path: data\ntrain: train/images\nval: val/images\ntest: test/images\nnames:\n  0: smoke\n  1: fire\n",
        encoding="utf-8",
    )
    print(f"Moved {len(val_names)} image/label pairs to data/val; manifest: {manifest_path}; config: {yaml_path}")


if __name__ == "__main__":
    main()
