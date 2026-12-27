"""Small checks for E10. No real model, video collection or GPU required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from src.video import benchmark
from src.video.metrics import aggregate, clip_metrics, timing


def rows(states):
    names = {"A": "alert", "R": "review", "-": "no_candidate"}
    return [dict(time_s=i, decision=names[s]) for i, s in enumerate(states)]


class VideoMetricsTest(unittest.TestCase):
    def test_input_directory_defaults_to_reviewed_clips_and_allows_override(self):
        parser = benchmark.build_parser()
        self.assertEqual(parser.parse_args([]).inputs, benchmark.ROOT / "runs/e10/ready20")
        custom = Path("runs/e10/new_clips")
        self.assertEqual(parser.parse_args(["--inputs", str(custom)]).inputs, custom)

    def test_false_alarms_are_runs_and_exposure_is_pooled(self):
        first = clip_metrics("background", 6, rows("AAR-AA"))
        other = clip_metrics("background", 4, rows("AA--"))
        ongoing = clip_metrics("ongoing", 3, rows("AAA"))
        self.assertEqual(first["alert_episodes"], 2)
        self.assertEqual(first["alert_switches"], 2)
        self.assertAlmostEqual(first["stability"], .6)
        data = aggregate([first, other, ongoing])
        self.assertAlmostEqual(data["false_alarms_per_hour"], 1080.)
        self.assertEqual(data["adjacency_pairs"], 10)
        self.assertEqual(data["alert_switches"], 3)
        self.assertEqual(data["onset_clips"], 0)

    def test_missing_labels_are_not_zero_delay_or_zero_false_alarms(self):
        only = clip_metrics("ongoing", .8, rows("A"))
        self.assertEqual(only["first_alert_s"], 0)
        self.assertIsNone(only["delay_s"])
        a = aggregate([only])
        for name in ("stability", "median_delay_s", "event_recall", "false_alarms_per_hour"):
            self.assertIsNone(a[name])

    def test_onset_and_preexisting_alarm(self):
        detected = clip_metrics("onset", 5, rows("AA-RA"), 1.25)
        self.assertEqual(detected["pre_onset_episodes"], 1)
        self.assertEqual(detected["delay_s"], 2.75)
        miss = clip_metrics("onset", 5, rows("AAAAA"), 1.25)
        self.assertEqual(miss["detection_status"], "no_new_alert")
        short = clip_metrics("onset", 2, rows("--"), 1.8)
        result = aggregate([detected, miss, short])
        self.assertEqual(result["no_post_onset_sample"], 1)
        self.assertAlmostEqual(result["event_recall"], 1/3)
        self.assertEqual(result["median_delay_s"], 2.75)
        self.assertEqual(clip_metrics("onset", 3, rows("-AA"), 1)["delay_s"], 0)

    def test_invalid_labels_or_timestamps(self):
        for kind, start in (("ongoing", 1), ("onset", None), ("onset", 0), ("onset", 3)):
            with self.assertRaises(ValueError):
                clip_metrics(kind, 3, rows("AAA"), start)
        with self.assertRaises(ValueError):
            clip_metrics("unlabeled", 2, rows("-") + rows("A"))

    def test_labels_and_duplicates(self):
        with TemporaryDirectory() as tmp, patch.object(benchmark, "open_video", return_value=(24, 72)):
            root = Path(tmp)
            clip = root / "videos/onset/one.mp4"
            clip.parent.mkdir(parents=True)
            clip.write_bytes(b"example")
            with self.assertRaises(ValueError):
                benchmark.inventory(root)
            (root / "onsets.csv").write_text("file,onset_s\none.mp4,1.4\n", encoding="utf-8")
            self.assertEqual(benchmark.inventory(root)[0]["onset_s"], 1.4)
            copy = root / "videos/background/two.mp4"
            copy.parent.mkdir()
            copy.write_bytes(clip.read_bytes())
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                benchmark.inventory(root)

    def test_sampling_timing_and_result_archive(self):
        cap = Mock()
        cap.get.side_effect = [0., 1001., 2002.]
        fps = 24000/1001
        clips = [dict(file="videos/ongoing/private.mp4", fps=fps, frame_count=60,
                      duration_s=60/fps, sha256="abc", kind="ongoing", onset_s=None)]
        predict = Mock(return_value=dict(decision="no_candidate", background_risk=None,
                                         boxes=[], alert_without_visible_box=False))
        with TemporaryDirectory() as tmp, patch.object(benchmark.cv2, "VideoCapture", return_value=cap), \
                patch.object(benchmark, "open_video", return_value=(fps, 60)), \
                patch.object(benchmark, "read_sample") as read:
            folder = Path(tmp)
            samples, results, perf = benchmark.measure(folder, clips, predict, lambda: None)
            self.assertEqual([c.args[1] for c in read.call_args_list], [0, 24, 48])
            cap.release.assert_called_once()
            data = dict(device_name="mock", clips=results, summary=aggregate(results),
                        performance=dict(perf, peak_allocated_mib=None))
            benchmark.save(folder, data, samples)
            with ZipFile(folder / "E10_results.zip") as z:
                self.assertEqual(set(z.namelist()), {"README.md", "clips.csv", "frames.csv", "metrics.json"})
                self.assertIsNone(json.loads(z.read("metrics.json"))["summary"]["event_recall"])
                for name in z.namelist():
                    self.assertNotIn(b"private.mp4", z.read(name))
        fixed = timing([dict(inference_ms=10, rss_mib=3), dict(inference_ms=30, rss_mib=4)], .1)
        self.assertEqual(fixed["detector_fps"], 50)
        self.assertEqual(fixed["pipeline_samples_per_s"], 20)


if __name__ == "__main__":
    unittest.main()
