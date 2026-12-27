"""Reproduce E13 offline using locked E11a decisions and recorded WebGPU timings."""
import argparse
import csv
import hashlib
import json
import math
import subprocess
from collections import Counter
from pathlib import Path

from src.paths import ROOT
from src.video.compare_policies import read_tables, replay


def distribution(values):
    ordered = sorted(values)
    if not ordered:
        return {"n": 0, "p50": None, "p95": None, "max": None}
    if not all(math.isfinite(v) and v >= 0 for v in ordered):
        raise ValueError("Invalid duration")

    def quantile(p):
        i = (len(ordered) - 1) * p
        lo = math.floor(i)
        return round(ordered[lo] + (i-lo)*(ordered[math.ceil(i)]-ordered[lo]), 4)

    return dict(n=len(ordered), p50=quantile(.5), p95=quantile(.95), max=quantile(1))


def summarize(rows):
    result = {}
    for kind in ("background", "ongoing", "unlabeled"):
        group = [row for row in rows if row["kind"] == kind]
        result[kind] = dict(
            clips=len(group), notified=sum(r["notices"] > 0 for r in group),
            no_notice=[r["clip"] for r in group if not r["notices"]],
            **{key: sum(r[key] for r in group) for key in ("samples", "alerts", "events", "repeated", "notices")},
            **{key: distribution(r[key] for r in group if r[key] is not None)
               for key in ("first_alert_s", "first_notice_s", "wait_s")})
    return result


def evaluate():
    reports = ROOT / "reports"
    source = reports / "video/e11a/risk_export"
    metrics = json.loads((source / "metrics.json").read_text(encoding="utf-8"))
    raw = (source / "frames.csv").read_bytes()
    clips, groups, has_risk, digest = read_tables(raw.replace(b"\r\n", b"\n"), metrics)
    if not has_risk or metrics["seed"] != 3407 or metrics["summary"]["onset_clips"]:
        raise ValueError("Expected E11a risk export without annotated onset")
    inputs = {p: [dict(clip=c["clip"], kind=c["kind"], duration_s=c["duration_s"],
                       frames=replay(groups[c["clip"]], p)) for c in clips]
              for p in ("e8", "visible", "risk")}
    process = subprocess.run(["node", "src/web/replay.js"], cwd=ROOT, input=json.dumps(inputs),
                             capture_output=True, text=True, check=True)
    rows = json.loads(process.stdout)
    reference = json.loads((reports / "web/e12/replay.json").read_text(encoding="utf-8"))
    if len(rows["e8"]) != len(reference) or any(
            any(actual[k] != v for k, v in expected.items())
            for expected, actual in zip(reference, rows["e8"])):
        raise ValueError("E12 replay counts changed")
    image_bytes = (reports / "web/e11d/rgb/by_image.csv").read_bytes().replace(b"\r\n", b"\n")
    images = list(csv.DictReader(image_bytes.decode("utf-8-sig").splitlines()))
    if len(images) != 128 or any(r["pt"] != r["browser"] or r["issues"] for r in images):
        raise ValueError("E11d RGB parity check failed")
    video = list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))
    return dict(seed=metrics["seed"], threshold=metrics["threshold"], sampling_hz=metrics["sampling_hz"],
                frames_sha256=digest, images_sha256=hashlib.sha256(image_bytes).hexdigest(),
                video_device=metrics["device_name"], background_s=metrics["summary"]["background_hours"]*3600,
                onset_delay_s=None, telegram_delivery_ms=None,
                timings_ms={"webgpu_worker": distribution(float(r["elapsed_ms"]) for r in images),
                            "webgpu_total": distribution(float(r["total_ms"]) for r in images),
                            "webgpu_first": float(images[0]["total_ms"]),
                            "video_inference": distribution(float(r["inference_ms"]) for r in video),
                            "video_read_and_inference": distribution(
                                float(r["read_ms"])+float(r["inference_ms"]) for r in video)},
                summary={p: summarize(data) for p, data in rows.items()}, by_clip=rows)


def summarize_session(data):
    """Summarize one exported tab. Never pool hardware, modes, test messages or failures."""
    if data.get("schema") != "canh-rung/e13/1":
        raise ValueError("Expected E13_results.json")
    samples, requests = data["samples"], data["requests"]
    if not samples and not requests:
        raise ValueError("Empty session")
    if any(r["status"] == "pending" for r in requests) or any(
            r["notification"] in ("encoding", "queued") for r in samples):
        raise ValueError("Export again after pending sends finish")
    segments = []
    for segment in sorted({s["segment"] for s in samples}):
        rows = [s for s in samples if s["segment"] == segment]
        start = [r["start_ms"] for r in rows]
        gaps = [b-a for a, b in zip(start, start[1:])]
        if any(g <= 0 for g in gaps):
            raise ValueError("Non-increasing sample timestamps")
        devices = {}
        for device in sorted({s["device"] for s in rows}):
            part = [r for r in rows if r["device"] == device]
            devices[device] = {k: distribution(r[k] for r in part) for k in ("processing_ms", "worker_ms")}
        segments.append(dict(segment=segment, mode=rows[0]["mode"], samples=len(rows), devices=devices,
                             first_processing_ms=rows[0]["processing_ms"],
                             observed_hz=round(len(gaps)*1000/sum(gaps), 4) if gaps else None,
                             capture_gap_ms=distribution(gaps),
                             alerts=sum(r["decision"] == "alert" for r in rows),
                             notices=dict(Counter(r["notification"] for r in rows))))
    telegram = {}
    for kind, photo in (("test", False), ("alert", False), ("alert", True)):
        rows = [r for r in requests if r["kind"] == kind and r["photo"] is photo]
        sent = [r for r in rows if r["status"] == ("sent_photo" if photo else "sent")]
        telegram[kind + ("_photo" if photo else "_text")] = dict(
            attempts=len(rows), accepted=len(sent), states=dict(Counter(r["status"] for r in rows)),
            accepted_request_ms=distribution(r["request_ms"] for r in sent),
            accepted_capture_to_response_ms=distribution(r["capture_to_response_ms"] for r in sent
                                                         if kind == "alert"))
    result = dict(segments=segments, telegram=telegram, dropped_samples=data["dropped_samples"],
                  dropped_requests=data["dropped_requests"])
    if "preparation" in data:
        prep = data["preparation"]
        result["preparation"] = dict(device=prep["device"], elapsed_ms=prep["elapsed_ms"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, help="Summarize a browser E13_results.json instead of replaying")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.session:
        report = summarize_session(json.loads(args.session.read_text(encoding="utf-8")))
        out = args.out or args.session.with_suffix(".summary.json")
        if out.resolve() == args.session.resolve():
            parser.error("Keep the session input separate from the summary")
    else:
        report = evaluate()
        out = args.out or ROOT / "runs/e13/replay.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
