"""Small local E9 tests. No network, checkpoint, webcam or validation data required."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from src.deployment import local_server
from src.risk.alert_risk import decide

ORIGIN = {"Origin": "http://127.0.0.1"}


class TestDemo(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((6, 9, 3), np.uint8)
        self.data = cv2.imencode(".png", self.frame)[1].tobytes()
        self.model = Mock(device="cpu", image={"thresholds": {"0.9": .69508}})
        self.model.analyze.return_value = {"decision": "review"}
        self.client = TestClient(local_server.create_app(self.model), base_url=ORIGIN["Origin"])
        self.addCleanup(self.client.close)

    def test_local_assets_and_samples(self):
        for route in ("/", "/style.css", "/temporal.js", "/app.js"):
            response = self.client.get(route)
            self.assertEqual(response.status_code, 200)
            self.assertIn("frame-ancestors 'none'", response.headers["Content-Security-Policy"])
        info = self.client.get("/api/info").json()
        self.assertEqual(info["threshold"], .69508)
        self.assertNotIn("url", info)
        self.assertEqual(self.client.get("/api/sample/best.pt").status_code, 404)

    def test_clip_range_and_allowlist(self):
        with TemporaryDirectory() as directory, patch.object(local_server, "ROOT", Path(directory)):
            (Path(directory) / "demo 1.mp4").write_bytes(b"0123456789")
            (Path(directory) / "best.pt").write_bytes(b"private")
            url = "/api/clip/demo%201.mp4"
            response = self.client.get(url, headers={"Range": "bytes=3-6"})
            self.assertEqual(response.status_code, 206)
            self.assertEqual(response.content, b"3456")
            self.assertEqual(response.headers["content-type"], "video/mp4")
            self.assertEqual(self.client.get(url, headers={"Sec-Fetch-Site": "cross-site"}).status_code, 403)
            self.assertEqual(self.client.get("/api/clip/best.pt").status_code, 404)

    def test_handoff_samples_are_allowlisted_outside_the_validation_split(self):
        with TemporaryDirectory() as folder, patch.object(local_server, "ROOT", Path(folder)), \
                patch.object(local_server, "EXAMPLES", Path(folder) / "absent"):
            samples = Path(folder) / "runs/e16/samples"
            samples.mkdir(parents=True)
            name = local_server.SAMPLES[0]
            (samples / name).write_bytes(self.data)
            (samples / "private.jpg").write_bytes(self.data)
            with TestClient(local_server.create_app(self.model), base_url=ORIGIN["Origin"]) as client:
                self.assertEqual(client.get("/api/info").json()["samples"], [name])
                self.assertEqual(client.get("/api/sample/" + name).content, self.data)
                self.assertEqual(client.get("/api/sample/private.jpg").status_code, 404)

    def test_origin_and_host(self):
        self.assertEqual(self.client.get("/", headers={"Host": "example.org"}).status_code, 400)
        for headers in ({}, {"Origin": "http://example.org"}):
            resp = self.client.post("/api/predict", headers=headers, content=self.data)
            self.assertEqual(resp.status_code, 403)
        self.model.analyze.assert_not_called()
        resp = self.client.post("/api/predict", headers=ORIGIN, content=self.data)
        self.assertEqual(resp.json(), {"decision": "review"})
        self.model.analyze.assert_called_once_with(self.data)

    def test_limits(self):
        self.model.analyze.side_effect = local_server.decode
        with patch.object(local_server, "MAX_BYTES", 3):
            self.assertEqual(self.client.post("/api/predict", headers=ORIGIN, content=self.data).status_code, 413)
        with patch.object(local_server, "MAX_PIXELS", 5):
            for data in (self.data, b"bad", b"", b"\xff\xd8\xff", self.data[:10]):
                self.assertEqual(self.client.post("/api/predict", headers=ORIGIN, content=data).status_code, 422)
        np.testing.assert_array_equal(local_server.decode(self.data), self.frame)

    def test_reuses_detector_and_preserves_e8_result(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "weights.pt"
            path.write_bytes(b"mock")
            with patch.object(local_server, "WEIGHTS", path), patch.object(local_server, "load_config", return_value={}):
                with self.assertRaises(ValueError):
                    local_server.Detector("cpu")
                with patch.object(local_server.runtime, "WEIGHTS_HASH", hashlib.sha256(b"mock").hexdigest()):
                    detector = local_server.Detector("cpu")
        with patch.object(local_server, "load_detector") as loader, patch.object(local_server, "predict_frame") as predict:
            predict.side_effect = lambda *args: {"decision": "alert", "boxes": [], "alert_without_visible_box": True}
            for _ in range(2):
                result = detector.analyze(self.data)
                self.assertTrue(result["alert_without_visible_box"])
                self.assertEqual((result["width"], result["height"]), (9, 6))
                self.assertIs(predict.call_args.args[1], loader.return_value)
                self.assertEqual(predict.call_args.args[3], .9)
            loader.assert_called_once()

    def test_config_validation(self):
        with TemporaryDirectory() as temp, patch.object(local_server, "ROOT", Path(temp)):
            path = Path(temp) / "reports/e8/demo.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"policy": "wrong"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                local_server.load_config("e8")

    def test_e8_actions_do_not_depend_on_display_cut(self):
        model = {"method": "confidence", "features": [], "candidate": .01, "thresholds": {"0.9": .2}}
        for conf, decision in [(.001,"no_candidate"), (.01,"review"), (.2,"alert")]:
            result = decide(model, [conf], [1], [.5], .9)
            self.assertEqual(result["decision"], decision)
            self.assertEqual(result["display_indices"], [])

    def test_local_video_uses_allowlist_and_waits_for_next(self):
        url = "ws://127.0.0.1/api/video"
        cap = Mock()
        cap.get.side_effect = {cv2.CAP_PROP_FPS: 23.976, cv2.CAP_PROP_FRAME_COUNT: 325,
                               cv2.CAP_PROP_POS_FRAMES: 0}.__getitem__
        cap.read.return_value = True, np.zeros((900, 1600, 3), np.uint8)
        with TemporaryDirectory() as tmp, patch.object(local_server, "ROOT", Path(tmp)), \
                patch.object(cv2, "VideoCapture", return_value=cap):
            clip = Path(tmp) / "test.mp4"
            clip.write_bytes(b"\x00\x00\x00\x1cftypiso5")
            self.assertEqual(self.client.get("/api/info").json()["videos"], [clip.name])
            with self.client.websocket_connect(url, headers=ORIGIN) as ws:
                ws.send_json({"project": "../test.mp4"})
                self.assertEqual(ws.receive()["code"], 1003)
            cap.open.assert_not_called()
            with self.client.websocket_connect(url, headers=ORIGIN) as ws:
                ws.send_json({"project": clip.name})
                self.assertAlmostEqual(ws.receive_json()["duration"], 325 / 23.976)
                cap.read.assert_not_called()
                ws.send_text("next")
                self.assertEqual(local_server.decode(ws.receive_bytes()).shape, (720, 1280, 3))
                ws.send_text("stop")
                self.assertEqual(ws.receive()["code"], 1000)
            cap.read.assert_called_once()
            self.assertEqual(cap.open.call_args.args[0], str(clip))
            self.assertEqual(cap.release.call_count, 2)

    def test_chunked_video_cleanup_and_completion(self):
        url = "ws://127.0.0.1/api/video"
        cap = Mock()
        cap.get.side_effect = [2, 3, 0, 1, 2]
        cap.read.return_value = True, self.frame
        data = b"\x00\x00\x00\x1cftypiso5"
        with patch.object(local_server, "VIDEO_CHUNK", 8), patch.object(cv2, "VideoCapture", return_value=cap):
            with self.client.websocket_connect(url, headers=ORIGIN) as ws:
                ws.send_json({"bytes": len(data)})
                for part in (data[:8], data[8:]):
                    self.assertEqual(ws.receive_json(), {"read": len(part)})
                    ws.send_bytes(part)
                self.assertEqual(ws.receive_json(), {"duration": 1.5})
                for _ in range(2):
                    ws.send_text("next")
                    np.testing.assert_array_equal(local_server.decode(ws.receive_bytes()), self.frame)
                self.assertEqual(ws.receive()["code"], 1000)
            self.assertFalse(Path(cap.open.call_args.args[0]).exists())
            cap.release.assert_called_once()

    def test_rtsp_reads_only_configured_source_and_releases(self):
        url = "rtsp://camera.invalid/view"
        cap = Mock()
        cap.read.side_effect = [(True, self.frame), (False, None)]
        with patch.dict("os.environ", E9_RTSP_URL=url), patch.object(cv2, "VideoCapture", return_value=cap):
            with TestClient(local_server.create_app(self.model), base_url=ORIGIN["Origin"]) as client:
                self.assertNotIn(url, client.get("/api/info").text)
                with client.websocket_connect("ws://127.0.0.1/api/camera", headers=ORIGIN) as ws:
                    self.assertEqual(local_server.decode(ws.receive_bytes()).shape, self.frame.shape)
                    self.assertEqual(ws.receive()["type"], "websocket.close")
        self.assertEqual(cap.open.call_args.args[0], url)
        cap.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
