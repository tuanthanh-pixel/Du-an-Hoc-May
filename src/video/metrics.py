"""E10 metrics on ordered E8 decisions. Video time and computation time are separate."""
from statistics import median

import numpy as np


def clip_metrics(kind, duration, frames, onset=None):
    if not frames or kind not in {"background", "ongoing", "onset", "unlabeled"}:
        raise ValueError("Missing samples or unknown label")
    if (kind == "onset") != (onset is not None) or onset is not None and not 0 < onset < duration:
        raise ValueError("Expected a known event start strictly inside the onset clip")
    times = [row["time_s"] for row in frames]
    if not all(0 <= t < duration for t in times) or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("Invalid video timestamps")
    states = [row["decision"] for row in frames]
    if set(states) - {"alert", "review", "no_candidate"}:
        raise ValueError("Unexpected E8 decision")
    alerts = [s == "alert" for s in states]
    starts = [t for i, t in enumerate(times) if alerts[i] and (i == 0 or not alerts[i-1])]
    flips = sum(a != b for a, b in zip(alerts, alerts[1:]))
    longest = run = 0
    for alert in alerts:
        run = run + 1 if alert else 0
        longest = max(longest, run)

    # Require a new alert after the annotated onset. A pre-existing alarm
    # continuing across the onset cannot establish time to detection.
    status, delay, pre = "not_applicable", None, None
    if onset is not None:
        pre = sum(t < onset for t in starts)
        detected = next((t for t in starts if t >= onset), None)
        if detected is not None:
            status, delay = "detected", detected - onset
        elif times[-1] < onset:
            status = "no_post_onset_sample"
        else:
            status = "no_new_alert"

    return dict(kind=kind, duration_s=duration, onset_s=onset, samples=len(times),
                alerts=sum(alerts), reviews=states.count("review"),
                no_candidate=states.count("no_candidate"), alert_fraction=sum(alerts)/len(times),
                alert_episodes=len(starts), first_alert_s=starts[0] if starts else None,
                longest_alert_samples=longest, alert_switches=flips,
                stability=1-flips/(len(times)-1) if len(times)>1 else None,
                pre_onset_episodes=pre, detection_status=status, delay_s=delay)


def aggregate(clips):
    background = [c for c in clips if c["kind"] == "background"]
    hours = sum(c["duration_s"] for c in background)/3600
    false = sum(c["alert_episodes"] for c in background)
    events = [c for c in clips if c["kind"] == "onset"]
    delays = [c["delay_s"] for c in events if c["delay_s"] is not None]
    comparisons = sum(c["samples"]-1 for c in clips)
    flips = sum(c["alert_switches"] for c in clips)
    return dict(clips=len(clips), samples=sum(c["samples"] for c in clips),
                background_clips=len(background), background_hours=hours,
                false_alert_episodes=false if hours else None,
                false_alarms_per_hour=false/hours if hours else None,
                onset_clips=len(events), detected=len(delays),
                no_post_onset_sample=sum(c["detection_status"] == "no_post_onset_sample" for c in events),
                event_recall=len(delays)/len(events) if events else None,
                median_delay_s=median(delays) if delays else None,
                adjacency_pairs=comparisons, alert_switches=flips,
                stability=1-flips/comparisons if comparisons else None)


def timing(frames, elapsed):
    ms = [r["inference_ms"] for r in frames]
    return dict(mean_ms=float(np.mean(ms)), p50_ms=float(np.median(ms)),
                p95_ms=float(np.percentile(ms, 95)), detector_fps=1000*len(ms)/sum(ms),
                pipeline_samples_per_s=len(ms)/elapsed, wall_s=elapsed,
                peak_sampled_rss_mib=max(r["rss_mib"] for r in frames))
