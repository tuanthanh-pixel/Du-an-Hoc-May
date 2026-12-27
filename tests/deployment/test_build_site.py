"""Lightweight static packaging checks. No model inference or camera access."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.deployment import build_site as web


class BrowserBundleTests(unittest.TestCase):
    def test_viewer_uses_device_mode(self):
        html = web.viewer().decode("utf-8")
        self.assertIn('data-device="browser"', html)
        self.assertLess(html.index('/client.js'), html.index('/app.js'))
        self.assertNotIn('data-mode="rtsp"', html)
        self.assertNotIn("verify.html", html)

    def test_rejects_wrong_transfer_before_writing_any_files(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / "inputs.zip"
            source.write_bytes(b"invalid")
            site = Path(folder) / "site"
            with self.assertRaises(ValueError):
                web.build(source, site)
            self.assertFalse(site.exists())

    def test_private_replay_is_only_added_to_memory(self):
        folder = web.ROOT / "runs/e11c"
        inputs, results = folder / "E11c_inputs.zip", folder / "E11c_results.zip"
        if not (inputs.exists() and results.exists() and web.ORT.exists()):
            self.skipTest("Requires local E11c ZIPs and installed runtime")
        with TemporaryDirectory() as work:
            site = Path(work) / "site"
            files = web.build(inputs, site)
            public = set(files)
            self.assertNotIn("best.pt", public)
            self.assertTrue(all(len(b) <= 25 * 1024**2 for b in files.values()))
            self.assertFalse(any(n.endswith((".jpg", ".zip", ".pt")) for n in public))
            web.add_validation(files, inputs, results)
            self.assertEqual(len(json.loads(files["expected.json"])["rows"]), 128)
            self.assertEqual(sum(n.startswith("samples/") for n in files), 128)
            self.assertEqual({path.name for path in site.iterdir()}, public)
            self.assertNotIn("expected.json", public)
            self.assertNotIn(b"browserSamples", (site / "client.js").read_bytes())
            self.assertIn(b"browserSamples", files["client.js"])
