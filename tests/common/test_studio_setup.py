"""네트워크와 추론 패키지 없이 새 설치와 기존 파일 보존을 확인한다."""

import hashlib
import io
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from edge_asr.dataset import load_manifest
from edge_asr.tools.data import download, official_sample, studio_setup
from edge_asr.tools.probes import studio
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

    @patch.object(studio_setup, "download", side_effect=lambda _, out, limit: out.write(b"good"))
    def test_reuse_and_refuse_overwrite(self, fetch):
        for check in (False, False, True):
            studio_setup.ensure_file(self.file, "url", self.sha, check=check)
        self.file.write_bytes(b"local")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            studio_setup.ensure_file(self.file, "url", self.sha, check=False)
        self.assertEqual(self.file.read_bytes(), b"local")
        fetch.assert_called_once()

    @patch.object(studio_setup, "download", side_effect=lambda _, out, limit: out.write(b"bad"))
    def test_bad_download_and_offline_check_leave_no_file(self, fetch):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            studio_setup.ensure_file(self.file, "url", self.sha, check=False)
        self.assertEqual(list(self.file.parent.iterdir()), [])
        with self.assertRaises(FileNotFoundError):
            studio_setup.ensure_file(self.file, "url", self.sha, check=True)
        fetch.assert_called_once()

    @patch.object(download.time, "sleep")
    @patch.object(download.urllib.request, "urlopen")
    def test_retry_discards_truncated_response_and_enforces_size(self, urlopen, sleep):
        partial = io.BytesIO(b"partial")
        partial.headers = {"Content-Length": "10"}
        good = io.BytesIO(b"good")
        good.headers = {"Content-Length": "4"}
        oversized = io.BytesIO(b"oversize")
        oversized.headers = {}
        urlopen.side_effect = [partial, good, oversized]
        url = "https://example.org/sample"
        self.assertEqual(download.fetch(url, 10), (b"good", good.headers))
        sleep.assert_called_once_with(1)
        with self.assertRaisesRegex(ValueError, "크기 제한"):
            download.fetch(url, 4)
        self.assertEqual(urlopen.call_count, 3)

    @patch.object(official_sample, "WAV_SHA256", hashlib.sha256(b"sample").hexdigest())
    def test_clean_collection_uses_operating_settings(self):
        def fixture(path, url, sha256, *, check):
            if path.name == "0.wav":
                path.parent.mkdir(parents=True)
                path.write_bytes(b"sample")

        with patch.object(studio_setup, "ensure_file", side_effect=fixture) as ensure:
            studio_setup.prepare(self.root, check=False)
        self.assertEqual(ensure.call_count, 5)
        with patch("edge_asr.viewer.runs.load_manifest", wraps=load_manifest) as load:
            library = Library(
                self.root, [], [], [], collection=self.root / "configs/zipformer/quickstart.toml"
            )
            load.assert_called_once()
        catalog = library.catalog()
        self.assertEqual(catalog["runs"], [])
        self.assertTrue(catalog["allow_browser_microphone"])
        self.assertEqual(catalog["datasets"][0]["sources"], catalog["profiles"][0]["sources"])
        expected = tomllib.loads((ROOT / "configs/listener_zipformer_b14.toml").read_text())
        expected["manifest"] = "data/evaluation/official-test0.jsonl"
        expected["replay"]["caption_runtime"] = ".venv-studio"
        self.assertEqual(library.profiles, {"listener_quickstart": expected})

    @patch.object(studio, "package_version", return_value="0.0")
    def test_wrong_package_points_to_installer(self, _version):
        with self.assertRaisesRegex(RuntimeError, "numpy.*install.sh"):
            studio.check_packages(ROOT)

    @patch.object(studio.socket, "socket")
    def test_busy_port_does_not_start_a_server(self, socket):
        probe = socket.return_value.__enter__.return_value
        probe.bind.side_effect = OSError("busy")
        with self.assertRaisesRegex(RuntimeError, "127.0.0.1:8765"):
            studio.check_port()
        probe.listen.assert_not_called()

    @patch.object(studio.subprocess, "run")
    def test_host_never_reports_board_ready(self, run):
        with patch.object(studio, "BOARD", self.root / "missing"):
            studio.check_board(required=False)
            with self.assertRaisesRegex(RuntimeError, "Raspberry Pi 5"):
                studio.check_board(required=True)
        run.assert_not_called()

    @patch.object(studio, "source_dirty", return_value=True)
    def test_board_rejects_dirty_checkout_before_opening_studio(self, dirty):
        board = self.root / "model"
        board.write_text("Raspberry Pi 5")
        with (
            patch.object(studio, "BOARD", board),
            self.assertRaisesRegex(RuntimeError, "git status"),
        ):
            studio.check_board(required=True)
        dirty.assert_called_once()

    @patch.object(studio, "source_dirty", return_value=False)
    @patch.object(studio.platform, "machine", return_value="aarch64")
    @patch.object(studio.shutil, "which", return_value="/bin/tool")
    @patch.object(studio.thermal, "sample")
    @patch.object(studio.subprocess, "run")
    def test_pi_checks_are_read_only(self, run, sample, _which, _machine, _dirty):
        board = self.root / "model"
        board.write_bytes(b"Raspberry Pi 5 Model B Rev 1.0\0")
        frequencies = self.root / "scaling_available_frequencies"
        frequencies.write_text("1500000 2400000")
        sample.return_value = {
            "temperature_mc": 45200,
            "cpu0_freq_khz": 1600000,
            "history_limits": 0,
            "current_limits": 0,
        }
        with patch.object(studio, "BOARD", board), patch.object(studio, "POLICY", self.root):
            run.return_value.returncode = 0
            studio.check_board(required=True)
            self.assertEqual(
                run.call_args.args[0],
                ["sudo", "-n", "-l", "tee", str(self.root / "scaling_max_freq")],
            )
            run.return_value.returncode = 1
            with self.assertRaisesRegex(RuntimeError, "sudo"):
                studio.check_board(required=True)
            frequencies.write_text("2400000")
            with self.assertRaisesRegex(RuntimeError, "1.5GHz"):
                studio.check_board(required=True)
            sample.return_value["current_limits"] = 1
            with self.assertRaisesRegex(RuntimeError, "current_undervoltage"):
                studio.check_board(required=True)
            sample.return_value["current_limits"] = None
            with self.assertRaisesRegex(RuntimeError, "telemetry_unavailable"):
                studio.check_board(required=True)
            self.assertEqual(run.call_count, 2)
