"""Exercise the handoff manifest without reading private project assets."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.deployment import handoff


class HandoffTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def manifest(self, hashes):
        data = {"commit": "test", "sha256": hashes}
        (self.root / handoff.MANIFEST).write_text(json.dumps(data), encoding="utf-8")

    def test_check_extracted_files_and_detect_corruption(self):
        file = self.root / "sample.bin"
        file.write_bytes(b"original")
        self.manifest({file.name: handoff.digest(b"original")})
        handoff.verify(self.root)
        file.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            handoff.verify(self.root)
        file.unlink()
        with self.assertRaises(FileNotFoundError):
            handoff.verify(self.root)

    def test_reject_empty_and_external_entries(self):
        self.manifest({})
        with self.assertRaisesRegex(ValueError, "Empty"):
            handoff.verify(self.root)
        self.manifest({"../outside": "ignored"})
        with self.assertRaisesRegex(ValueError, "outside"):
            handoff.verify(self.root)

    def test_existing_delivery_is_preserved(self):
        output = self.root / "previous.zip"
        output.write_bytes(b"existing")
        with patch.object(handoff, "OUTPUT", output), self.assertRaises(FileExistsError):
            handoff.build()
        self.assertEqual(output.read_bytes(), b"existing")
