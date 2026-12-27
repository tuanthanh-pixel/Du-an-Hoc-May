"""Short synthetic trajectories, no video decoding or model inference."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from src.video import benchmark
from src.video.compare_policies import POLICIES, RISK_POLICIES, evaluate, read_archive, replay
from src.video.metrics import aggregate


def example(values):
    return [dict(time_s=i, index=i*30, score=q, visible=int(q is not None),
                 risks=[] if q is None else [.3],
                 decision="no_candidate" if q is None else ("alert" if q >= .69508 else "review"))
            for i, q in enumerate(values)]


def marks(frames, policy):
    return "".join({"alert": "A", "review": "R", "no_candidate": "-"}[r["decision"]]
                   for r in replay(frames, policy))


class TemporalTest(TestCase):
    def test_causal_and_clip_reset(self):
        a = example([.9, .2, .8, .6, None, .9])
        for policy in POLICIES + RISK_POLICIES:
            expected = marks(a, policy)
            for n in range(1, len(a)+1):
                self.assertEqual(marks(a[:n], policy), expected[:n])
            self.assertEqual(expected[4], "-")
        self.assertEqual(marks(example([.99]), "vote_2of3"), "R")
        self.assertEqual(marks(example([.63]), "hysteresis"), "R")

    def test_hysteresis_and_smoothing(self):
        self.assertEqual(marks(example([.61,.75,.61,.55,.61]), "hysteresis"), "RAARR")
        self.assertEqual(marks(example([.95,.5,.5,None,.95]), "ema"), "AAR-A")

    def test_voting_delays_and_releases(self):
        f = example([.9,.1,.9,.9,.1,.1])
        self.assertEqual(marks(f, "vote_2of3"), "RRAAAR")
        self.assertEqual(marks(f, "two_in_row"), "RRRARR")
        self.assertEqual(marks(example([.9,.9,None]), "vote_2of3"), "RA-")

    def test_visibility_and_risk_are_distinct(self):
        f = example([.9,.8,.9,.95])
        f[0].update(visible=0, risks=[])
        f[1].update(risks=[.95])
        f[2].update(visible=2, risks=[.8,.5])
        self.assertEqual(marks(f, "visible"), "RAAA")
        self.assertEqual(marks(f, "risk"), "RRAA")
        self.assertEqual(marks(f, "vote_visible"), "RRAA")
        self.assertEqual(marks(f, "vote_risk"), "RRRA")

    def test_roundtrip_and_lost_clips(self):
        cap = Mock()
        cap.get.side_effect = [0, 1000, 2000]
        clip = dict(file="videos/ongoing/clip.mp4", fps=30, frame_count=90, duration_s=3,
                    sha256="abc", kind="ongoing", onset_s=None)
        predict = Mock(side_effect=[
            dict(decision=r["decision"], boxes=[dict(fp_risk=.9, **{"class":"smoke"})],
                 background_risk=1-r["score"], alert_without_visible_box=False)
            for r in example([.9,.2,.1])])
        with TemporaryDirectory() as tmp, patch.object(benchmark.cv2, "VideoCapture", return_value=cap), \
                patch.object(benchmark, "open_video", return_value=(30,90)), \
                patch.object(benchmark, "read_sample"):
            out = Path(tmp)
            rows, clips, perf = benchmark.measure(out, [clip], predict, lambda: None, box_risks=True)
            data = dict(sampling_hz=1, threshold=.6950797158083031, device_name="fake",
                        clips=clips, summary=aggregate(clips), performance=dict(perf, peak_allocated_mib=None))
            benchmark.save(out, data, rows)
            path = out / "E11a_results.zip"
            loaded, groups, has_risk, _ = read_archive(path)
            self.assertTrue(has_risk)
            summary, _, timeline = evaluate(loaded, groups, has_risk)
            self.assertEqual(timeline[0]["visible"], "alert")
            self.assertEqual(timeline[0]["risk"], "review")
            vote = next(r for r in summary if r["policy"]=="vote_2of3")
            self.assertEqual(vote["lost_clips"], ["video_001"])
            self.assertIsNone(vote["median_first_shift_s"])
            rows[0]["box_risks"] = "[]"
            bad = out / "bad"
            bad.mkdir()
            benchmark.save(bad, data, rows)
            with self.assertRaisesRegex(ValueError, "risks"):
                read_archive(bad / path.name)
