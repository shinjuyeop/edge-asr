"""네트워크와 추론 패키지 없이 새 설치와 기존 파일 보존을 확인한다."""

import hashlib
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from edge_asr.tools.data import official_sample, studio_setup
from edge_asr.viewer.runs import Library

ROOT = Path(__file__).resolve().parents[2]


class StudioSetupTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "configs").symlink_to(ROOT / "configs", target_is_directory=True)
        self.file = self.root / "models/example"
        self.sha = hashlib.sha256(b"good").hexdigest()

    @patch.object(studio_setup, "fetch", return_value=(b"good", {}))
    def test_reuse_and_refuse_overwrite(self, fetch):
        for check in (False, False, True):
            studio_setup.ensure_file(self.file, "url", self.sha, check=check)
        self.file.write_bytes(b"local")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            studio_setup.ensure_file(self.file, "url", self.sha, check=False)
        self.assertEqual(self.file.read_bytes(), b"local")
        fetch.assert_called_once()

    @patch.object(studio_setup, "fetch", return_value=(b"bad", {}))
    def test_bad_download_and_offline_check_leave_no_file(self, fetch):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            studio_setup.ensure_file(self.file, "url", self.sha, check=False)
        self.assertEqual(list(self.file.parent.iterdir()), [])
        with self.assertRaises(FileNotFoundError):
            studio_setup.ensure_file(self.file, "url", self.sha, check=True)
        fetch.assert_called_once()

    @patch.object(official_sample, "WAV_SHA256", hashlib.sha256(b"sample").hexdigest())
    def test_clean_collection_uses_operating_settings(self):
        def fixture(path, url, sha256, *, check):
            if path.name == "0.wav":
                path.parent.mkdir(parents=True)
                path.write_bytes(b"sample")

        with patch.object(studio_setup, "ensure_file", side_effect=fixture) as ensure:
            studio_setup.prepare(self.root, check=False)
        self.assertEqual(ensure.call_count, 5)
        library = Library(
            self.root, [], [], [], collection=self.root / "configs/zipformer/quickstart.toml"
        )
        catalog = library.catalog()
        self.assertEqual(catalog["runs"], [])
        self.assertTrue(catalog["allow_browser_microphone"])
        self.assertEqual(catalog["datasets"][0]["sources"], catalog["profiles"][0]["sources"])
        expected = tomllib.loads((ROOT / "configs/listener_zipformer_b14.toml").read_text())
        expected["manifest"] = "data/evaluation/official-test0.jsonl"
        expected["replay"]["caption_runtime"] = ".venv-studio"
        self.assertEqual(library.profiles, {"listener_quickstart": expected})
