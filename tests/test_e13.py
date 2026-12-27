import unittest

from src.reporting.system_metrics import distribution, evaluate, summarize_session


class E13Tests(unittest.TestCase):
    def test_locked_replay_and_missing_onset(self):
        result = evaluate()
        self.assertIsNone(result["onset_delay_s"])
        self.assertIsNone(result["telegram_delivery_ms"])
        self.assertEqual(result["timings_ms"]["webgpu_worker"]["p50"], 60.1)
        self.assertEqual(result["timings_ms"]["video_inference"]["n"], 534)
        e8 = result["summary"]["e8"]
        self.assertEqual(e8["ongoing"]["no_notice"], ["video_016"])
        self.assertEqual(e8["ongoing"]["wait_s"]["n"], 11)
        self.assertEqual(e8["background"]["notices"], 2)
        self.assertEqual(result["summary"]["continuous"]["ongoing"]["notified"], 7)
        self.assertEqual(result["summary"]["risk"]["ongoing"]["notified"], 9)

    def test_missing_is_not_zero(self):
        self.assertIsNone(distribution([])["p95"])
        with self.assertRaises(ValueError):
            distribution([float("nan")])

    def test_session_separates_modes_devices_and_success(self):
        samples = [dict(segment=segment, mode="video", start_ms=timestamp, device=device,
                        worker_ms=30, processing_ms=50, decision="review", notification="none")
                   for segment, timestamp, device in [(1, 0, "webgpu"), (1, 1100, "wasm"), (2, 8000, "wasm")]]
        requests = [dict(kind="test", photo=False, status="sent", request_ms=200),
                    dict(kind="alert", photo=True, status="limited", request_ms=50, capture_to_response_ms=150),
                    dict(kind="alert", photo=True, status="sent_photo", request_ms=800, capture_to_response_ms=950)]
        result = summarize_session(dict(schema="canh-rung/e13/1", dropped_samples=0, dropped_requests=0,
                                        samples=samples, requests=requests))
        self.assertEqual(result["segments"][0]["observed_hz"], .9091)
        self.assertEqual(len(result["segments"][0]["devices"]), 2)
        self.assertIsNone(result["segments"][1]["observed_hz"])
        alerts = result["telegram"]["alert_photo"]
        self.assertEqual((alerts["attempts"], alerts["accepted"]), (2, 1))
        self.assertEqual(alerts["accepted_capture_to_response_ms"]["p50"], 950)
        self.assertIsNone(result["telegram"]["test_text"]["accepted_capture_to_response_ms"]["p50"])
