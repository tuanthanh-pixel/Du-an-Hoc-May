"""Offline video benchmark for locked E8. See docs/evaluation/video.md for the input layout."""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from time import perf_counter, process_time
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import psutil

from src.risk.alert_risk import ROOT, load_detector, predict_frame
from src.runtime import CONFIG_HASHES, WEIGHTS_HASH, check_weights, load_config, open_video, read_sample
from src.video.metrics import aggregate, clip_metrics, timing

RUN = ROOT / "runs/e10"
WARMUP = 3
KINDS = ("background", "onset", "ongoing", "unlabeled")


@contextmanager
def video(path):
    cap = cv2.VideoCapture()
    try:
        try:
            fps, count = open_video(cap, path)
        except (cv2.error, ValueError) as error:
            raise ValueError(f"Cannot read video metadata: {path}") from error
        if fps < 1 or count < 1:
            raise ValueError(f"Expected at least one frame per second: {path}")
        yield cap, fps, count
    finally:
        cap.release()


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            sha.update(block)
    return sha.hexdigest()


def inventory(folder):
    onsets = {}
    labels = folder / "onsets.csv"
    if labels.exists():
        with labels.open(encoding="utf-8-sig", newline="") as f:
            table = csv.DictReader(f)
            if table.fieldnames != ["file", "onset_s"]:
                raise ValueError("Expected CSV header file,onset_s")
            for row in table:
                name = row["file"]
                if not name or name in onsets:
                    raise ValueError(f"Missing or repeated onset filename: {name}")
                onsets[name] = float(row["onset_s"])
    clips = []
    seen = set()
    for path in sorted((folder / "videos").rglob("*")):
        if not path.is_file() or path.name in {".gitkeep", "Thumbs.db", ".DS_Store"}:
            continue
        kind = path.parent.name
        if (path.parent.parent != folder / "videos" or kind not in KINDS
                or path.suffix.lower() not in {".mp4", ".webm"}):
            raise ValueError(f"Expected videos/<kind>/<clip>.mp4 or .webm: {path}")
        onset = onsets.pop(path.name, None) if kind == "onset" else None
        with video(path) as (_, fps, count):
            duration = count / fps
        if kind == "onset" and (onset is None or not 0 < onset < duration):
            raise ValueError(f"Missing or invalid onset in onsets.csv: {path.name}")
        signature = digest(path)
        if signature in seen:
            raise ValueError(f"Duplicate video: {path.name}")
        seen.add(signature)
        clips.append(dict(file=path.relative_to(folder).as_posix(), kind=kind, onset_s=onset,
                          sha256=signature, fps=fps, frame_count=count, duration_s=duration))
    if onsets or not clips:
        raise ValueError(f"No video or unmatched onset labels: {sorted(onsets)}")
    return clips


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(data):
    def value(x, suffix=""):
        return "N/A" if x is None else f"{x:.3f}{suffix}"

    a, t = data["summary"], data["performance"]
    lines = [
        "# E10 · Cảnh báo E8 trên video",
        "",
        f"Thiết bị {data['device_name']}. Đã lấy {a['samples']} mẫu từ {a['clips']} clip ở 1 Hz.",
        f"Thời gian suy luận trung bình {t['mean_ms']:.2f} ms, "
        f"p50 {t['p50_ms']:.2f} ms, p95 {t['p95_ms']:.2f} ms.",
        f"Thông lượng mô hình {t['detector_fps']:.2f} FPS. Cả bước đọc và xử lý đạt "
        f"{t['pipeline_samples_per_s']:.2f} mẫu/giây, không gồm giao diện.",
        f"CPU tiến trình {t['cpu_core_pct']:.1f}% theo đơn vị một lõi. "
        f"RSS lấy mẫu cao nhất {t['peak_sampled_rss_mib']:.1f} MiB. "
        f"VRAM PyTorch cấp phát cao nhất {value(t['peak_allocated_mib'], ' MiB')}.",
        "",
        f"- Độ ổn định {value(a['stability'])} trên {a['adjacency_pairs']} cặp liên tiếp. "
        "Luôn im lặng cũng có thể đạt độ ổn định 1.",
        f"- Báo giả mỗi giờ {value(a['false_alarms_per_hour'])} trên "
        f"{a['background_hours']:.5f} giờ nền đã gán nhãn.",
        f"- Cảnh báo mới sau mốc khởi phát {a['detected']}/{a['onset_clips']} clip. "
        f"Recall sự kiện {value(a['event_recall'])}. Độ trễ trung vị trên các ca phát hiện "
        f"{value(a['median_delay_s'], ' s')}.",
        "",
        "N/A nghĩa là thiếu dữ liệu phù hợp. Độ trễ tính trên trục thời gian video. "
        "Chỉ tính trạng thái cảnh báo toàn ảnh, chưa xác minh vị trí bằng nhãn hộp.",
        "",
        "| Clip | Nhóm | Mẫu | Cảnh báo | Đợt | Đổi trạng thái | Cảnh báo đầu (s) | Trễ (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for c in data["clips"]:
        lines.append(f"| {c['clip']} | {c['kind']} | {c['samples']} | {c['alerts']} | "
                     f"{c['alert_episodes']} | {c['alert_switches']} | "
                     f"{value(c['first_alert_s'])} | {value(c['delay_s'])} |")
    return "\n".join(lines) + "\n"


def save(out, data, rows):
    write_csv(out / "clips.csv", data["clips"])
    write_csv(out / "frames.csv", rows)
    (out / "metrics.json").write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                                  allow_nan=False), encoding="utf-8")
    (out / "README.md").write_text(report(data), encoding="utf-8")
    archive = out / ("E11a_results.zip" if "box_risks" in rows[0] else "E10_results.zip")
    with ZipFile(archive, "x", compression=ZIP_DEFLATED) as z:
        for name in ("README.md", "metrics.json", "clips.csv", "frames.csv"):
            z.write(out / name, name)
    with ZipFile(archive) as z:
        if z.testzip() is not None:
            raise OSError("Corrupt E10 archive")
    print(f"Return this file: {archive}")


def measure(folder, clips, predict, synchronize, *, box_risks=False):
    proc = psutil.Process()
    rows, results = [], []
    cpu_start, start = process_time(), perf_counter()
    for number, item in enumerate(clips, 1):
        key = f"video_{number:03}"
        print(f"{key} ({number}/{len(clips)}) {item['kind']}", flush=True)
        batch = []
        with video(folder / item["file"]) as (cap, fps, count):
            if count != item["frame_count"] or fps != item["fps"]:
                raise ValueError("Video metadata changed")
            for second in range(math.ceil(item["duration_s"])):
                index = min(round(second * fps), count - 1)
                before = perf_counter()
                frame = read_sample(cap, index)
                timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if not math.isfinite(timestamp) or abs(timestamp - index/fps) > .51/fps:
                    raise ValueError(f"{key}: timestamps not reliable, use constant frame rate")
                synchronize()
                ready = perf_counter()
                result = predict(frame)
                synchronize()
                end = perf_counter()
                risk = result["background_risk"]
                boxes = result["boxes"]
                batch.append(dict(clip=key, index=index, time_s=timestamp,
                                  decision=result["decision"], score=None if risk is None else 1-risk,
                                  smoke=sum(b["class"] == "smoke" for b in boxes),
                                  fire=sum(b["class"] == "fire" for b in boxes),
                                  alert_without_visible_box=result["alert_without_visible_box"],
                                  read_ms=1000*(ready-before), inference_ms=1000*(end-ready),
                                  rss_mib=proc.memory_info().rss/2**20))
                if box_risks:
                    batch[-1]["box_risks"] = json.dumps([b["fp_risk"] for b in boxes], allow_nan=False)
        metrics = clip_metrics(item["kind"], item["duration_s"], batch, item["onset_s"])
        results.append(dict(clip=key, sha256=item["sha256"], source_fps=fps, source_frames=count, **metrics))
        rows.extend(batch)
    elapsed = perf_counter() - start
    cpu = 100*(process_time() - cpu_start)/elapsed
    return rows, results, dict(timing(rows, elapsed), cpu_core_pct=cpu)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=RUN / "ready20",
                        help="Video input directory (default: runs/e10/ready20)")
    parser.add_argument("--out", type=Path, default=RUN / "evaluation")
    parser.add_argument("--device", choices=["cuda:0", "cpu"], default="cuda:0")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--box-risks", action="store_true",
                        help="Export visible E7b FP risks in E11a_results.zip for temporal replay")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    folder, out = args.inputs.resolve(), args.out.resolve()
    if not folder.is_dir():
        parser.error(f"Missing input directory: {folder}. Extract E10_inputs_20clips.zip "
                     "or specify --inputs. See docs/evaluation/video.md.")
    weights = folder / "best.pt"
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    check_weights(weights)
    image = load_config("e8", folder / "e8.json")
    box = load_config("e7b", folder / "e7b.json")
    clips = inventory(folder)
    print(f"Locked E8 OK. {len(clips)} clips, {sum(math.ceil(c['duration_s']) for c in clips)} samples")
    for kind in KINDS:
        print(kind, sum(c["kind"] == kind for c in clips))

    import torch
    gpu = args.device.startswith("cuda")
    if gpu and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Check PyTorch CUDA on the benchmark computer.")
    if version("ultralytics") != "8.4.239":
        parser.error("Use ultralytics==8.4.239 as in E8")
    name = torch.cuda.get_device_name(0) if gpu else (platform.processor() or "CPU")
    print(name)
    if args.check:
        return
    if out.exists():
        parser.error(f"Choose a fresh --out directory. Already exists: {out}")
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    torch.manual_seed(3407)
    net = load_detector(weights, args.device)

    def predict(frame):
        return predict_frame(frame, net, image, .9, args.device, box)

    def synchronize():
        if gpu:
            torch.cuda.synchronize()

    with video(folder / clips[0]["file"]) as (cap, _, _):
        frame = read_sample(cap, 0)
    for _ in range(WARMUP):
        predict(frame)
    synchronize()
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    rows, results, perf = measure(folder, clips, predict, synchronize, box_risks=args.box_risks)
    perf["peak_allocated_mib"] = torch.cuda.max_memory_allocated()/2**20 if gpu else None
    perf["peak_reserved_mib"] = torch.cuda.max_memory_reserved()/2**20 if gpu else None
    data = dict(device=args.device, device_name=name, torch=torch.__version__, opencv=cv2.__version__,
                ultralytics=version("ultralytics"), seed=3407, warmup=WARMUP, sampling_hz=1,
                threshold=image["thresholds"]["0.9"], weights_sha256=WEIGHTS_HASH,
                config_sha256=CONFIG_HASHES, performance=perf, clips=results, summary=aggregate(results))
    out.mkdir(exist_ok=False, parents=True)
    save(out, data, rows)


if __name__ == "__main__":
    main()
