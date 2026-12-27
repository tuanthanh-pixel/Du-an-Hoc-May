"""Aggregate archived E8 predictions and draw the comparison without running YOLO."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.risk.alert_data import sha256
from src.risk.alert_risk import CANDIDATE, ROOT
from src.risk.calibrate_alerts import POLICIES, TARGET, save_json

LABELS = ("YOLO11n gốc", "E1 · Confidence", "E1 · Ngữ cảnh", "E6 · Ngữ cảnh + u", "E8 · Ngưỡng theo nhóm")


def breakdown(frame, report, best_col):
    """Partition misses into absent correct detections and rejected valid candidates."""
    positive = frame.category != "background"
    candidate = frame[best_col] >= CANDIDATE
    alarm = frame.e8_alert
    review = ~alarm & (frame.e8_score > 0)
    if (candidate & ~positive).any() or (alarm & (frame.e8_score == 0)).any():
        raise ValueError("Inconsistent outcomes")
    expected = report["models"]["e8"]
    for key, mask in (("false_alarms", alarm & ~positive), ("review", review),
                      ("missed_no_correct_candidate", positive & ~candidate),
                      ("missed_by_gate", positive & candidate & ~alarm)):
        if int(mask.sum()) != expected[key]:
            raise ValueError(f"Inconsistent {key}")
    result = {}
    for name in ("background", "smoke", "fire", "both"):
        sel = frame.category == name
        result[name] = dict(images=int(sel.sum()), alerts=int((sel & alarm).sum()),
                            review=int((sel & review).sum()),
                            no_candidate=int((sel & ~alarm & ~review).sum()))
        if name != "background":
            result[name].update(correct_alerts=int((sel & alarm & candidate).sum()),
                                missed_detector=int((sel & ~candidate).sum()),
                                missed_gate=int((sel & candidate & ~alarm).sum()),
                                alerts_without_tp=int((sel & alarm & ~candidate).sum()))
    return result


def plot(validation, final, dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    fig.subplots_adjust(left=.20, right=.95, bottom=.22, top=.76, wspace=.26)
    y = np.arange(len(LABELS))
    for ax, key, title in zip(axes, ("recall", "fpr"), ("Recall · cao hơn tốt hơn", "FPR · thấp hơn tốt hơn")):
        max_x = 0.
        for source, dy, color, legend in ((validation, -.15, "#18736b", "Validation · 5 phần"),
                                         (final, .15, "#39499b", "Test đã lọc · ngưỡng cố định")):
            vals = [source["models"][k][key] for k in POLICIES]
            max_x = max(max_x, max(vals))
            ax.scatter(vals, y+dy, s=55, color=color, label=legend, zorder=3)
            for j, value in enumerate(vals):
                ax.annotate(f"{100*value:.2f}%".replace(".", ","), (value, j+dy),
                            xytext=(8, 0), textcoords="offset points", color=color,
                            va="center", weight="bold" if j == 4 else "normal")
        if key == "recall":
            ax.axvline(TARGET, lw=1.2, color="#ad6224", linestyle="--")
            ax.set_xlim(.70, 1.05)
            ax.set_xticks([.70, .80, .90, 1.])
        else:
            ax.set_xlim(0, max(.04, max_x * 1.29))
            ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=5))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_ylim(len(y)-.55, -.55)
        ax.set_yticks(y, LABELS if key == "recall" else [""]*len(y))
        ax.grid(axis="x", color="#e6e9ee")
        ax.tick_params(length=0, labelcolor="#334559", pad=9)
        ax.spines[:].set_visible(False)
        ax.set_title(title, loc="left", fontsize=12, weight="bold", color="#19314b", pad=12)
    fig.text(.04, .91, "E8   /   Cảnh báo theo ảnh", fontsize=19, weight="bold", color="#19314b")
    fig.text(.04, .845, "Vạch đứt đánh dấu mục tiêu recall 90%. E6 và E8 có cùng ngưỡng trong lần chốt cuối.",
             fontsize=11, color="#42566a")
    axes[0].legend(loc="lower left", bbox_to_anchor=(.03, .02), bbox_transform=fig.transFigure,
                   ncol=2, frameon=False)
    fig.savefig(dest, dpi=145, facecolor="white")
    plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dir", type=Path, default=ROOT / "reports/e8")
    root = cli.parse_args().dir
    validation = json.loads((root / "validation.json").read_text(encoding="utf-8"))
    final = json.loads((root / "test.json").read_text(encoding="utf-8"))
    if final["lock_sha256"] != sha256(root / "locked.json"):
        raise ValueError("Locked protocol does not match the final results")
    frames = [pd.read_csv(root / f"{name}.csv") for name in ("validation", "test")]
    if not frames[1][["image", "group"]].equals(pd.read_csv(root / "clean.csv")):
        raise ValueError("Test rows differ from the clean manifest")
    breakdowns = {"validation": breakdown(frames[0], validation, "best_tp"),
                  "test": breakdown(frames[1], final, "beta_best_tp")}
    save_json(root / "errors.json", breakdowns)
    plot(validation, final, root / "comparison.png")


if __name__ == "__main__":
    main()
