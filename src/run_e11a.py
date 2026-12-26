"""Causal replay of E8 alerts on previously exported E10 video samples."""
import argparse
import csv
import hashlib
import io
import json
import math
from collections import deque
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from src.video_metrics import aggregate, clip_metrics

ROOT = Path(__file__).resolve().parents[1]
THRESHOLD = 0.6950797158083031
ALPHA = 0.5
MARGIN = 0.1
MAX_RISK = 0.5
POLICIES = ("e8", "ema", "vote_2of3", "hysteresis", "two_in_row", "visible", "vote_visible")
RISK_POLICIES = ("risk", "vote_risk")


def replay(frames, policy):
    """One independent clip. Only current and past 1 Hz samples are available."""
    if policy not in POLICIES + RISK_POLICIES:
        raise ValueError(policy)
    window = deque(maxlen=3)
    active = False
    smooth = None
    output = []
    for frame in frames:
        q = frame["score"]
        evidence = frame["decision"] == "alert"
        if policy in RISK_POLICIES:
            evidence = evidence and any(r <= MAX_RISK for r in frame["risks"])
        if policy in ("visible", "vote_visible"):
            evidence = evidence and frame["visible"] > 0
        window.append(evidence)
        if q is None:
            active = False
            smooth = None
        elif policy == "ema":
            smooth = q if smooth is None else ALPHA*q + (1-ALPHA)*smooth
            active = smooth >= THRESHOLD
        elif policy in ("vote_2of3", "vote_visible", "vote_risk"):
            active = sum(window) >= 2
        elif policy == "two_in_row":
            active = len(window) >= 2 and window[-1] and window[-2]
        elif policy == "hysteresis":
            active = q >= (THRESHOLD - MARGIN if active else THRESHOLD)
        else:
            active = evidence
        state = "no_candidate" if q is None else ("alert" if active else "review")
        output.append(dict(time_s=frame["time_s"], decision=state))
    return output


def read_archive(path):
    with ZipFile(path) as z:
        if not {"metrics.json", "frames.csv"}.issubset(z.namelist()):
            raise ValueError("Missing E10 tables")
        raw = z.read("frames.csv")
        metrics = json.loads(z.read("metrics.json"))
    return read_tables(raw, metrics)


def read_tables(raw, metrics):
    """Validate the same E10 tables from either a ZIP or an archived report."""
    if metrics["sampling_hz"] != 1 or metrics["threshold"] != THRESHOLD:
        raise ValueError("Expected locked E8 at 1 Hz")
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    has_risk = "box_risks" in reader.fieldnames
    groups = {}
    for row in reader:
        group = groups.setdefault(row["clip"], [])
        score = float(row["score"]) if row["score"] else None
        if score is not None and not 0 <= score <= 1:
            raise ValueError("Invalid score")
        expected = "no_candidate" if score is None else ("alert" if score >= THRESHOLD else "review")
        if expected != row["decision"]:
            raise ValueError("Score and E8 decision disagree")
        visible = int(row["fire"]) + int(row["smoke"])
        if has_risk:
            risks = json.loads(row["box_risks"])
            if not isinstance(risks, list) or len(risks) != visible or any(
                    type(r) not in (int, float) or not 0 <= r <= 1 for r in risks):
                raise ValueError("Invalid E7b box risks")
        else:
            risks = None
        group.append(dict(index=int(row["index"]), time_s=float(row["time_s"]), score=score,
                          decision=expected, visible=visible, risks=risks))
    clips = metrics["clips"]
    if len(groups) != len(clips) or len({c["sha256"] for c in clips}) != len(clips):
        raise ValueError("Missing or duplicated clips")
    if set(groups) != {c["clip"] for c in clips}:
        raise ValueError("Clip IDs do not match")
    for clip in clips:
        group = groups[clip["clip"]]
        fps = clip["source_fps"]
        if len(group) != clip["samples"] or len(group) != math.ceil(clip["duration_s"]):
            raise ValueError("Incorrect sample count")
        for second, frame in enumerate(group):
            idx = min(round(second * fps), clip["source_frames"]-1)
            if frame["index"] != idx or abs(frame["time_s"]*fps - idx) > .51:
                raise ValueError("Missing or misordered samples")
        ref = clip_metrics(clip["kind"], clip["duration_s"], group, clip["onset_s"])
        if any(clip[k] != v for k, v in ref.items()):
            raise ValueError("E10 per-clip baseline does not reproduce")
    for key, value in aggregate(clips).items():
        reported = metrics["summary"][key]
        if value != reported and not (isinstance(value, float) and isinstance(reported, float)
                                      and math.isclose(value, reported, rel_tol=1e-12)):
            raise ValueError(f"E10 aggregate baseline does not reproduce: {key}")
    return clips, groups, has_risk, hashlib.sha256(raw).hexdigest()


def summarize(policy, results, refs):
    summary = dict(policy=policy, **aggregate(results))
    for kind, prefix in (("ongoing", "pos"), ("background", "bg"), ("unlabeled", "unknown")):
        subset = [r for r in results if r["kind"] == kind]
        summary[prefix+"_clips"] = len(subset)
        summary[prefix+"_ever"] = sum(bool(r["alerts"]) for r in subset)
        for key in ("alerts", "samples", "alerts_with_box", "alert_switches"):
            summary[prefix+"_"+key] = sum(r[key] for r in subset)
    ongoing = [r for r in results if r["kind"] == "ongoing"]
    summary["first_sample_alert"] = sum(r["first_alert_s"] == 0 for r in ongoing)
    delays = []
    lost = []
    for r in ongoing:
        ref = refs[r["clip"]]["first_alert_s"]
        if ref is not None:
            if r["first_alert_s"] is None:
                lost.append(r["clip"])
            else:
                delays.append(r["first_alert_s"]-ref)
    summary.update(lost_clips=lost, paired_clips=len(delays),
                   median_first_shift_s=median(delays) if delays else None,
                   max_first_shift_s=max(delays) if delays else None,
                   review_samples=sum(r["reviews"] for r in results))
    return summary


def evaluate(clips, groups, has_risk):
    refs = {c["clip"]: c for c in clips}
    by_clip, timeline, summaries = [], [], []
    policies = POLICIES + (RISK_POLICIES if has_risk else ())
    for c in clips:
        frames = groups[c["clip"]]
        clip_rows = [dict(clip=c["clip"], index=f["index"], time_s=f["time_s"],
                          score=f["score"], visible=f["visible"]) for f in frames]
        for policy in policies:
            states = replay(frames, policy)
            for row, state in zip(clip_rows, states):
                row[policy] = state["decision"]
            result = clip_metrics(c["kind"], c["duration_s"], states, c["onset_s"])
            visible = sum(s["decision"] == "alert" and f["visible"] > 0 for s, f in zip(states, frames))
            by_clip.append(dict(clip=c["clip"], policy=policy, alerts_with_box=visible, **result))
        timeline.extend(clip_rows)
    for policy in policies:
        summaries.append(summarize(policy, [r for r in by_clip if r["policy"] == policy], refs))
    return summaries, by_clip, timeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "runs/e10/E10_results.zip")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/e11a/replay")
    args = parser.parse_args()
    clips, groups, has_risk, digest = read_archive(args.source)
    summary, by_clip, timeline = evaluate(clips, groups, has_risk)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in (("clips", by_clip), ("frames", timeline)):
        with (args.out / f"{name}.csv").open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    data = dict(source_frames_sha256=digest, threshold=THRESHOLD, alpha=ALPHA, margin=MARGIN,
                max_risk=MAX_RISK, has_risk=has_risk, summary=summary)
    (args.out / "metrics.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    print("policy | bg episodes | bg samples | ongoing clips | ongoing samples | stability | lost")
    for s in summary:
        print(s["policy"], s["false_alert_episodes"], s["bg_alerts"], s["pos_ever"],
              s["pos_alerts"], round(s["stability"], 4), s["lost_clips"], sep=" | ")
    if not has_risk:
        print("E7b risk ablations unavailable: frames.csv has no box_risks column.")


if __name__ == "__main__":
    main()
