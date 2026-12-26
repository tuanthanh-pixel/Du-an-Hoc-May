"""Audit archived metrics and render the final comparisons without running YOLO."""
import csv
import json
from math import isclose
from pathlib import Path

from src.risk.alert_data import sha256

REPORTS = Path(__file__).resolve().parents[1] / "reports"
OUT = REPORTS / "e15"
GREEN, INK, BLUE = "#00795D", "#183447", "#51728C"
POLICIES = {"baseline": "YOLO11n", "confidence": "Beta · confidence",
            "context": "Beta · ngữ cảnh", "e6": "E6 · ngưỡng cũ", "e8": "E8 · ngữ cảnh + u"}


def read_json(name):
    return json.loads((REPORTS / name).read_text(encoding="utf-8-sig"))


def read_csv(name):
    with (REPORTS / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def detectors():
    rows = []
    for label, path in [("YOLO11n", "baseline/results.csv"),
                        ("Dirichlet", "edl/results_yolo11n_edl-3.csv"),
                        ("Beta", "edl/results_yolo11n_edl_beta.csv")]:
        best = max(read_csv(f"model/{path}"), key=lambda r: float(r["metrics/mAP50-95(B)"]))
        rows.append(dict(model=label, epoch=int(best["epoch"]),
                         precision=float(best["metrics/precision(B)"]),
                         recall=float(best["metrics/recall(B)"]),
                         map50=float(best["metrics/mAP50(B)"]),
                         map50_95=float(best["metrics/mAP50-95(B)"])))
    return rows


def box_scores():
    scores = read_json("e7b/metrics.json")["conditional"]
    rows = []
    for group in ("all", "conf_ge_0.25", "background_fp"):
        for name in ("confidence", "u", "neck", "spatial", "joint", "joint_u", "joint_u_minus_joint"):
            data = scores[group][name]
            low, high = data["ci95"]
            rows.append(dict(group=group, pairs=scores[group]["pairs"], score=name,
                             estimate=data["estimate"], low=low, high=high))
    return rows


def check_test(rows, results, manifest, lock):
    require([(r["image"], r["group"]) for r in rows] ==
            [(r["image"], r["group"]) for r in manifest], "E8 manifest mismatch")
    require(len({r["image"] for r in rows}) == len(rows) == results["images"], "Duplicate test rows")
    negatives = sum(r["category"] == "background" for r in rows)
    positives = len(rows) - negatives
    require((positives, negatives) == (results["positives"], results["negatives"]), "Test size")
    for name, metrics in results["models"].items():
        tp = "baseline_best_tp" if name == "baseline" else "beta_best_tp"
        threshold = metrics["threshold"]
        require(threshold == lock["models"][name]["thresholds"]["0.9"], f"{name} threshold changed")
        alerts = [r for r in rows if float(r[name + "_score"]) >= threshold]
        require(all((r[name + "_alert"] == "True") == (float(r[name + "_score"]) >= threshold)
                    for r in rows), f"{name} alert mismatch")
        false = sum(r["category"] == "background" for r in alerts)
        hits = sum(float(r[tp]) >= lock["candidate"] for r in alerts)
        visible = sum(float(r[tp]) >= lock["display"] for r in alerts)
        require(false == metrics["false_alarms"] and isclose(false / negatives, metrics["fpr"])
                and isclose(hits / positives, metrics["recall"])
                and isclose(visible / positives, metrics["visible_recall"]), f"{name} test mismatch")


def alerts():
    lock = read_json("e8/locked.json")
    test = read_json("e8/test.json")
    require(sha256(REPORTS / "e8/locked.json") == test["lock_sha256"]
            and sha256(REPORTS / "e8/clean.csv") == lock["manifest_sha256"], "E8 lock mismatch")
    require(lock["models"]["e8"] == read_json("e8/demo.json"), "E8 demo mismatch")
    manifest = read_csv("e8/clean.csv")
    check_test(read_csv("e8/test.csv"), test, manifest, lock)
    val = read_csv("e8/validation.csv")
    require(not {r["image"] for r in val}.intersection(r["image"] for r in manifest),
            "Overlapping validation and test filenames")
    groups = {}
    for r in val:
        require(groups.setdefault(r["group"], r["fold"]) == r["fold"], "Split pHash group")
    negatives = sum(r["category"] == "background" for r in val)
    positive = len(val) - negatives
    rows = []

    def append(split, label, metrics):
        pos, neg = (positive, negatives) if split == "validation" else (test["positives"], test["negatives"])
        recall, fpr = float(metrics["recall"]), float(metrics["fpr"])
        hits, false = round(recall * pos), int(metrics["false_alarms"])
        require(isclose(hits / pos, recall) and isclose(false / neg, fpr), f"Counts for {label}")
        rows.append(dict(split=split, model=label, hits=hits, positives=pos, recall=recall,
                         false_alarms=false, negatives=neg, fpr=fpr, visible_recall=metrics["visible_recall"]))

    for name, label in POLICIES.items():
        append("test", label, test["models"][name])
    validation = read_json("e8/validation.json")["models"]
    for name, label in POLICIES.items():
        append("validation", label, validation[name])
    for stage, policies in (("e8b", "DE"), ("e8c", "FGH"), ("e8e", "E")):
        data = read_json(f"alternatives/{stage}/metrics.json")
        require((data["split"], data["images"], data["groups"]) ==
                ("validation", len(val), len(groups)), f"Wrong split for {stage}")
        if stage == "e8b":
            data = data["ensemble"]
        elif stage == "e8e":
            data = data["models"]["mc10"]
        for policy in policies:
            label = "E8e · MC10 E" if stage == "e8e" else f"E8{stage[-1]} · {policy}"
            append("validation", label, data["policies"][policy])
    for row in read_csv("alternatives/e8d/validation_summary.csv"):
        if row["policy"] in ("I", "J", "K", "L"):
            append("validation", "E8d · " + row["policy"], dict(row, recall=row["image_recall"]))
    return sorted(rows, key=lambda row: row["model"].startswith("E8e"))


def charts(tables):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    def canvas(title, note, panels, height):
        fig = Figure(figsize=(10.6, height), facecolor="white")
        fig.text(.035, 1 - .21 / height, title, fontsize=16, color=INK, weight="bold", va="top")
        fig.text(.035, 1 - .60 / height, note, fontsize=10, color=BLUE, va="top")
        axes = fig.subplots(1, panels, squeeze=False)[0]
        fig.subplots_adjust(left=.24, right=.96, top=1 - 1.42 / height, bottom=.48 / height, wspace=.18)
        for ax in axes:
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, colors=INK, pad=7)
            ax.grid(axis="x", color="#DAE5E9", linewidth=.8)
            ax.set_axisbelow(True)
        return fig, axes

    for split, title, note in [
        ("test", "Cảnh báo trên tập test đã lọc", "1.272 ảnh dương và 691 ảnh nền  •  Giữ nguyên ngưỡng đã khóa"),
        ("validation", "Các phương án trên validation", "1.942 ảnh dương và 1.332 ảnh nền  •  5 phần theo nhóm pHash  •  Mục tiêu recall 90%")
    ]:
        rows = [r for r in tables["alerts"] if r["split"] == split]
        fig, axes = canvas(title, note, 2, 2.5 + len(rows) * .39)
        for ax, field, label in zip(axes, ("recall", "fpr"), ("Recall  ↑", "Tỷ lệ báo giả  ↓")):
            ax.set_title(label, color=INK, loc="left", weight="bold", pad=11)
            ax.set_yticks(range(len(rows)), [r["model"] if field == "recall" else "" for r in rows])
            ax.set_ylim(len(rows) - .4, -.6)
            recall_range = (.87, .97) if split == "validation" else (.94, 1)
            ax.set_xlim(*(recall_range if field == "recall" else (0, .085)))
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            if field == "recall" and split == "validation":
                ax.axvline(.90, ls="--", lw=1, color="#B47732")
            for i, row in enumerate(rows):
                value = row[field]
                color = GREEN if row["model"] == POLICIES["e8"] else BLUE
                ax.scatter(value, i, color=color, s=49, zorder=3)
                ax.annotate(f"{value:.2%}".replace(".", ","), (value, i), (8, 0),
                            textcoords="offset points", va="center", color=color, weight="bold", fontsize=9)
                if color == GREEN:
                    ax.axhspan(i - .47, i + .47, color="#E4F5EE", zorder=0)
        fig.savefig(OUT / f"{split}.png", dpi=155)

    fig, (ax,) = canvas("Khả năng nhận biết hộp sai ở cùng mức confidence",
                        "6.407 cặp FP–TP  •  Confidence ≥ 0,25  •  Khoảng tin cậy 95% theo nhóm pHash", 1, 5)
    rows = [r for r in tables["boxes"] if r["group"] == "conf_ge_0.25" and "minus" not in r["score"]]
    ax.set_yticks(range(len(rows)), ["1 − confidence", "Beta u", "Neck", "Không gian", "Kết hợp", "Kết hợp + u"])
    ax.set_ylim(len(rows) - .35, -.65)
    ax.set_xlim(.40, .74)
    ax.axvline(.50, color="#B47732", linestyle="--")
    ax.set_title("Conditional AUROC   •   0,50 tương ứng xếp hạng ngẫu nhiên", loc="left", color=INK, fontsize=11)
    for i, row in enumerate(rows):
        color = GREEN if row["score"] == "joint_u" else BLUE
        ax.hlines(i, row["low"], row["high"], color=color, linewidth=2)
        ax.scatter(row["estimate"], i, color=color, s=49)
        ax.text(.73, i, f"{row['estimate']:.4f}".replace(".", ","), ha="right", va="center", color=color, weight="bold")
    fig.savefig(OUT / "boxes.png", dpi=155)


def main():
    tables = dict(detectors=detectors(), boxes=box_scores(), alerts=alerts())
    OUT.mkdir(exist_ok=True)
    for name, rows in tables.items():
        with (OUT / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    charts(tables)
    print(f"Verified E8 and exported {len(tables)} tables and 3 plots to {OUT}")


if __name__ == "__main__":
    main()
