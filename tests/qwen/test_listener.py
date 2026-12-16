"""실제 모델 없이 청취 시간축·실패·음원 보존·HTTP 경계를 검증한다."""

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import unittest
from array import array
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from edge_asr.artifacts import digest, write_json, write_jsonl
from edge_asr.browser_microphone import FRAMES, UPLOAD_HEADER, BrowserInput
from edge_asr.config import load_evaluation_config
from edge_asr.dataset import Audio, load_audio, prepare_track, write_wav
from edge_asr.replay import argument_parser
from edge_asr.streaming import run_paced
from edge_asr.viewer.analysis import compact_event, source_metrics
from edge_asr.viewer.launch import hailo_worker_prefix, microphone_args, replay_args
from edge_asr.viewer.runs import Library, Run
from edge_asr.viewer.server import ASSETS, handler


def event(job, start, end, published, text, *, kind="final", status="success", type="result"):
    return {
        "type": type,
        "job_id": job,
        "segment_id": job,
        "start_frame": start,
        "end_frame": end,
        "published_s": published,
        "hypothesis": text,
        "displayed": True,
        "kind": kind,
        "status": status,
    }


class ListenerTests(unittest.TestCase):
    def test_microphone_reference_is_never_an_option(self):
        for reference in ("--help", "-앞 문장", "--fast", ""):
            mic = {"seconds": 30, "reference": reference}
            args = argument_parser().parse_args(
                [
                    "--output",
                    "unused",
                    "--manifest",
                    "test.jsonl",
                    *microphone_args(mic, self.output, browser=True),
                ]
            )
            self.assertEqual(args.reference, reference)
            self.assertFalse(args.fast)

    def test_hailo_device_availability_keeps_the_last_execution_failure(self):
        note = "Hailo infer 4"
        self.library.hailo_last = {"status": "failed", "error": {"message": note}}
        with patch.object(os, "access", return_value=False):
            status = self.library.hailo_status()
            self.assertEqual(status["status"], "unavailable")
            self.assertEqual(status["last_failure"], note)
        with patch.object(os, "access", return_value=True):
            self.assertEqual(self.library.hailo_status(), {"status": "last_failed", "reason": note})

    def test_shared_profiles_parse_with_tracked_model_configs_without_local_assets(self):
        root = Path(__file__).resolve().parents[2]
        tracked = set(
            subprocess.check_output(
                ["git", "ls-files", "configs"], cwd=root, text=True
            ).splitlines()
        )
        profiles = sorted(name for name in tracked if Path(name).match("listener*.toml"))
        self.assertTrue(profiles)
        # 자산 없는 루트에서도 같은 변환기·parser를 사용한다. 모델 설정만 원본에서 읽는다.
        with tempfile.TemporaryDirectory() as temporary:
            missing_root = Path(temporary)
            for name in profiles:
                with self.subTest(profile=name):
                    profile = tomllib.loads((root / name).read_text())
                    self.assertIn(profile["config"], tracked)
                    config = load_evaluation_config(root / profile["config"])
                    self.assertIn(
                        config["model"]["family"], ("qwen3_asr", "qwen3_gguf", "zipformer")
                    )
                    if config["model"]["family"] == "zipformer":
                        self.assertIn("endpoint_silence_s", config["model"])
                    args = argument_parser().parse_args(
                        replay_args(
                            missing_root,
                            profile,
                            missing_root / "run",
                            missing_root / profile["manifest"],
                        )
                    )
                    self.assertEqual(args.config, missing_root / profile["config"])
                    self.assertEqual(args.vad_model, missing_root / profile["vad_model"])
                    self.assertFalse(args.config.exists())
                    self.assertFalse(args.manifest.exists())
                    self.assertFalse(args.vad_model.exists())
                    for key, value in profile.get("replay", {}).items():
                        if key == "caption_runtime":
                            value = Path(value)
                        self.assertEqual(getattr(args, key), value)

    def test_hailo_live_worker_pins_assets_and_requires_the_device(self):
        self.assertEqual(hailo_worker_prefix(self.root, {}), [])
        profile = {"hailo": {}}
        for key in ("preload", "cnn_stack_hef"):
            path = self.root / key
            path.write_bytes(key.encode())
            profile["hailo"][key] = key
            profile["hailo"][key + "_sha256"] = digest(path)
        with (
            patch.object(os, "access", return_value=False),
            self.assertRaisesRegex(ValueError, "장치가 준비"),
        ):
            hailo_worker_prefix(self.root, profile)
        with patch.object(os, "access", return_value=True):
            args = hailo_worker_prefix(self.root, profile)
            self.assertIn(f"EDGE_ASR_HAILO_CNN_STACK_HEF={self.root / 'cnn_stack_hef'}", args)
            (self.root / "preload").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "해시"):
                hailo_worker_prefix(self.root, profile)

    def test_profile_option_errors_are_not_reported_as_missing_assets(self):
        profile = {"config": "absent.toml", "vad_model": "absent.onnx"}
        for replay in ({"partial_mode": "typo"}, {"unknown_option": 1}):
            profile["replay"] = replay
            with self.subTest(replay=replay), patch("sys.stderr"), self.assertRaises(SystemExit):
                argument_parser().parse_args(
                    replay_args(self.root, profile, self.output, self.manifest)
                )
        profile["replay"] = {"config": "override.toml"}
        with self.assertRaisesRegex(ValueError, "연속 입력 옵션"):
            replay_args(self.root, profile, self.output, self.manifest)

    def test_library_owns_process_state_for_http_snapshot(self):
        self.assertFalse(self.library.state(self.run.id)["can_stop"])
        self.library.active_id = self.run.id
        self.library.process = Mock()
        self.library.process.poll.return_value = None
        self.assertTrue(self.library.state(self.run.id)["can_stop"])
        self.library.active_id = "other"
        self.assertFalse(self.library.state(self.run.id)["can_stop"])
        self.library.active_id = self.run.id
        self.library.process.poll.return_value = 0
        self.assertFalse(self.library.state(self.run.id)["can_stop"])

    @unittest.skipUnless(shutil.which("node"), "원음별 재생 모의 검사에 Node.js 필요")
    def test_source_review_transport(self):
        result = subprocess.run(
            [shutil.which("node"), "--test", str(Path(__file__).with_name("listener_review.mjs"))],
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_microphone_recording_uses_own_hash_and_segment_metrics(self):
        self.worker.update(
            input={"kind": "microphone", "reference": ""},
            audio=load_audio(self.root / "a.wav", 16000).metadata(),
            segments=[{"segment_id": 0, "owned_start_frame": 0, "owned_end_frame": 3200}],
        )
        write_json(self.output / "worker.json", self.worker)
        write_jsonl(self.output / "jobs.jsonl", [event(0, 0, 3200, 0.4, "가나다라")])
        (self.output / "recording.wav").write_bytes((self.root / "a.wav").read_bytes())
        value = self.run.snapshot()
        self.assertEqual(value["sources"][0]["id"], "speech-1")
        self.assertEqual(value["summary"]["first_s"]["mean"], 0.4)
        self.assertEqual(self.library.audio(self.run), self.output / "recording.wav")
        (self.output / "recording.wav").write_bytes(b"changed")
        self.run.audio_path = None
        with self.assertRaises(Exception):
            self.library.audio(self.run)

    def test_microphone_finish_is_graceful_idempotent_and_rejects_other_runs(self):
        self.library.active_id = self.run.id
        self.library.process = Mock()
        self.library.process.poll.return_value = None
        self.worker.update(input={"kind": "microphone"}, status="replaying")
        write_json(self.output / "worker.json", self.worker)
        for _ in range(2):
            self.assertEqual(self.library.finish(self.run.id), {"status": "draining"})
        self.assertTrue((self.output / "viewer-finish.json").exists())
        self.library.process.send_signal.assert_not_called()
        with self.assertRaises(ValueError):
            self.library.finish("other")
        self.worker.pop("input")
        write_json(self.output / "worker.json", self.worker)
        with self.assertRaises(ValueError):
            self.library.finish(self.run.id)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "run"
        self.output.mkdir()
        wav = self.root / "a.wav"
        write_wav(wav, [1200] * 3200)
        self.manifest = self.root / "manifest.jsonl"
        write_jsonl(
            self.manifest,
            [
                {
                    "id": "a",
                    "audio_path": str(wav),
                    "reference": "가나다라",
                    "audio_sha256": digest(wav),
                }
            ],
        )
        audio, sources, _ = prepare_track(self.root, self.manifest)
        self.worker = {
            "kind": "qwen3_paced_partial_replay",
            "status": "completed",
            "sources": sources,
            "audio": audio.metadata(),
            "settings": {"gap_s": 0},
            "telemetry": {"complete": True, "dropped_chunks": 0},
            "final_transcript_score": {"cer": 0.0},
        }
        write_json(self.output / "worker.json", self.worker)
        self.library = Library(self.root, [self.output], [], [self.manifest])
        self.run = next(iter(self.library.runs.values()))

    def test_failed_tokens_and_cross_source_captions_are_not_unique_firsts(self):
        sources = [{"id": "a", "start": 0, "end": 16000}, {"id": "b", "start": 16000, "end": 32000}]
        events = [
            event(0, 0, 8000, 0.7, "거짓", type="token", status="provisional"),
            event(0, 0, 8000, 0.9, None, status="failed"),
            event(1, 0, 18000, 1.8, "경계결과"),
            event(2, 18000, 32000, 2.2, "가", type="token", status="provisional"),
            event(2, 18000, 32000, 2.5, "가나다라"),
        ]
        result = source_metrics(sources, events)
        self.assertIsNone(result["rows"][0]["first_s"])
        self.assertAlmostEqual(result["rows"][1]["first_s"], 1.2)
        self.assertAlmostEqual(result["rows"][1]["first4_s"], 1.5)
        self.assertTrue(result["rows"][0]["ambiguous_final"])
        self.assertEqual(result["first_s"]["n"], 1)
        self.assertIsNone(result["first_s"]["p95"])

    def test_firsts_ignore_suppressed_prefix_and_keep_failure_outcomes(self):
        a = event(0, 0, 3200, 0.3, "가")
        hidden = event(1, 0, 3200, 0.2, "가나다라", type="token", status="provisional")
        hidden["displayed"] = False
        end = event(1, 0, 3200, 0.8, "가나다라")
        result = source_metrics(self.worker["sources"], [a, hidden, end])
        self.assertEqual(result["rows"][0]["first_s"], 0.3)
        self.assertEqual(result["rows"][0]["first4_s"], 0.8)

    def test_observed_changes_include_cancelled_tokens_without_changing_legacy_firsts(self):
        source = {"id": "one", "start": 0, "end": 48000}
        rows = [
            event(0, 0, 16000, at, text, type="token", kind="partial", status="provisional")
            for at, text in [(0.5, "한국어다"), (0.6, "한국어다"), (0.8, "한글이다"), (1.0, "한글")]
        ]
        rows += [
            {
                **event(0, 0, 16000, 1.1, None, kind="partial", status="cancelled"),
                "displayed": False,
            },
            event(1, 0, 48000, 3.5, "최종 자막"),
        ]
        for row in rows:
            row["segment_id"] = 0
        result = source_metrics([source], rows)["rows"][0]
        self.assertEqual(result["first_s"], 3.5)
        self.assertEqual(result["observed_first_s"], 0.5)
        self.assertEqual(result["observed_first4_s"], 0.5)
        self.assertEqual(result["content_updates_during_input"], 3)
        self.assertEqual(result["max_content_gap_s"], 2.0)

    def test_partial_line_is_read_once_after_completion(self):
        row = event(0, 0, 3200, 0.3, "가나다라")
        raw = json.dumps(row).encode()
        path = self.output / "jobs.jsonl"
        path.write_bytes(raw[:15])
        self.assertEqual(self.run.snapshot()["cursor"], 0)
        with path.open("ab") as f:
            f.write(raw[15:] + b"\n")
        self.assertEqual(len(self.run.snapshot()["events"]), 1)
        self.assertEqual(self.run.snapshot(1)["events"], [])
        self.assertEqual(self.run.offset, path.stat().st_size)

    def test_incremental_state_counts_results_once_for_all_cursors(self):
        path = self.output / "jobs.jsonl"
        failed = event(0, 0, 3200, 0.3, "", status="failed")
        cancelled = event(1, 0, 3200, 0.6, "", kind="partial", status="cancelled")
        write_jsonl(path, [failed])
        self.assertEqual(self.run.snapshot()["failed_calls"], 1)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(cancelled) + "\n")
        state = self.run.snapshot(1)
        self.assertEqual(state["events"], [compact_event(cancelled)])
        self.assertEqual(
            (state["failed_calls"], state["cancelled_calls"], state["end_s"]), (1, 1, 0.6)
        )
        state = self.run.snapshot(2)
        self.assertEqual(state["events"], [])
        self.assertEqual(
            (state["failed_calls"], state["cancelled_calls"], state["end_s"]), (1, 1, 0.6)
        )

    def test_growth_gap_measures_silence_between_growth_and_includes_track_edges(self):
        source = {"id": "a", "start": 0, "end": 48000}
        rows = [
            event(0, 0, 48000, 0.5, "가", type="token", status="provisional"),
            event(0, 0, 48000, 0.55, "가나", type="token", status="provisional"),
            event(1, 0, 48000, 1.6, "가", type="token", status="provisional"),
            event(1, 0, 48000, 1.7, "가나", type="token", status="provisional"),
            event(0, 0, 48000, 2.5, "가나다"),
            event(1, 0, 48000, 4, "가나다라"),
        ]
        for row in rows:
            row["segment_id"] = 0
        result = source_metrics([source], rows)["rows"][0]
        self.assertAlmostEqual(result["max_growth_gap_s"], 1.95)
        self.assertEqual(result["growth_updates_during_input"], 3)
        empty = source_metrics([source], [])["rows"][0]
        self.assertEqual(empty["max_growth_gap_s"], 3)
        self.assertIsNone(empty["first_s"])

    def test_incomplete_score_is_not_presented_as_full_cer(self):
        self.worker.update(status="failed", telemetry={"complete": False})
        write_json(self.output / "worker.json", self.worker)
        self.assertIsNone(self.run.snapshot()["score"])
        self.worker["telemetry"]["complete"] = True
        write_json(self.output / "worker.json", self.worker)
        self.assertEqual(self.run.snapshot()["score"]["cer"], 0)

    def test_guard_interruption_is_terminal_even_if_worker_snapshot_is_stale(self):
        self.worker["status"] = "replaying"
        self.worker["telemetry"] = {}
        write_json(self.output / "worker.json", self.worker)
        write_json(
            self.output / "execution.json", {"status": "blocked", "finished_at_utc": "fixture"}
        )
        state = self.run.snapshot()
        self.assertTrue(state["terminal"])
        self.assertEqual(state["status"], "interrupted")
        self.assertIsNone(state["score"])

    def test_reconstructed_audio_matches_original_and_does_not_touch_run(self):
        before = digest(self.output / "worker.json")
        audio = self.library.audio(self.run)
        self.assertTrue(audio.is_file())
        self.assertEqual(digest(audio), digest(self.root / "a.wav"))
        self.assertEqual(before, digest(self.output / "worker.json"))

    def test_wrong_pcm_and_mutated_cache_are_rejected(self):
        self.worker["audio"]["sha256"] = "f" * 64
        write_json(self.output / "worker.json", self.worker)
        with self.assertRaisesRegex(ValueError, "PCM"):
            self.library.audio(self.run)
        audio, _, _ = prepare_track(self.root, self.manifest)
        self.worker["audio"] = audio.metadata()
        write_json(self.output / "worker.json", self.worker)
        target = self.library.audio(self.run)
        target.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "해시"):
            self.library.audio(Run(self.output))

    def test_start_requires_ready_and_does_not_overwrite_previous_schedule(self):
        with self.assertRaises(ValueError):
            self.library.start(self.run.id)
        self.library.active_id = self.run.id
        self.library.process = Mock()
        self.library.process.poll.return_value = None
        self.worker["status"] = "ready"
        write_json(self.output / "worker.json", self.worker)
        value = self.library.start(self.run.id)
        self.assertGreater(value["start_monotonic_s"], time.perf_counter())
        before = digest(self.output / "viewer-start.json")
        self.assertEqual(value, self.library.start(self.run.id))
        self.assertEqual(before, digest(self.output / "viewer-start.json"))

    def test_ssh_device_session_owns_the_guard_until_it_finishes(self):
        from edge_asr.viewer.server import main

        wrapper = "results/maintenance/device setup.sh"
        with patch.object(sys, "argv", ["listen", "--ssh", "rp5", "--ssh-device-session", wrapper]):
            with patch("edge_asr.viewer.server.subprocess.call", return_value=0) as call:
                self.assertEqual(main(), 0)
        args = shlex.split(call.call_args.args[0][-1])
        self.assertEqual(
            args[args.index("exec") + 1 : args.index(".venv/bin/python")], ["bash", "--", wrapper]
        )
        self.assertIn("--wait-for-evaluation", args)
        self.library.process = Mock()
        self.library.wait_for_evaluation()
        self.library.process.wait.assert_called_once_with()
        self.library.process.send_signal.assert_not_called()
        with self.assertRaisesRegex(ValueError, "종료 중"):
            self.library.launch("test", "all")

    @patch("edge_asr.viewer.runs.os.killpg")
    def test_stop_waits_for_cleanup_is_idempotent_and_preserves_worker(self, killpg):
        self.worker.update(status="ready", telemetry={})
        write_json(self.output / "worker.json", self.worker)
        before = digest(self.output / "worker.json")
        self.library.active_id = self.run.id
        process = self.library.process = Mock()
        process.pid = 1234
        process.poll.return_value = None
        process.wait.side_effect = lambda **_: setattr(process.poll, "return_value", 0)
        self.assertEqual(self.library.stop(self.run.id), {"status": "stopped"})
        killpg.assert_called_once_with(process.pid, signal.SIGINT)
        process.wait.assert_called_once_with(timeout=15)
        self.assertEqual(self.library.stop(self.run.id), {"status": "stopped"})
        killpg.assert_called_once()
        self.assertEqual(digest(self.output / "worker.json"), before)
        self.assertEqual(self.run.snapshot()["status"], "interrupted")
        self.assertIsNone(self.run.snapshot()["score"])

    @patch("edge_asr.viewer.runs.os.killpg")
    def test_stop_timeout_keeps_run_reserved_and_does_not_interrupt_cleanup_twice(self, killpg):
        self.library.active_id = self.run.id
        process = self.library.process = Mock()
        process.pid = 1234
        process.poll.return_value = None
        process.wait.side_effect = subprocess.TimeoutExpired("guard", 15)
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "종료 중"):
                self.library.stop(self.run.id)
        killpg.assert_called_once_with(process.pid, signal.SIGINT)
        with self.assertRaisesRegex(ValueError, "이미 준비"):
            self.library.launch("unused", "all")
        with self.assertRaises(ValueError):
            self.library.start(self.run.id)
        process.poll.return_value = 0
        self.library.stop(self.run.id)
        self.assertTrue((self.output / "viewer-stop.json").exists())

    @patch("edge_asr.viewer.runs.os.killpg")
    def test_stale_stop_does_not_stop_a_newer_run(self, killpg):
        self.library.active_id = "newer"
        process = self.library.process = Mock()
        process.poll.return_value = None
        with self.assertRaises(ValueError):
            self.library.stop(self.run.id)
        killpg.assert_not_called()

    def test_launch_lease_survives_only_in_child_and_releases_after_stop_or_error(self):
        # CPU 가드처럼 Bash가 준비 완료 표식을 남긴 자식을 기다리는 동안 중단한다.
        self.library.profiles["test"] = {
            "config": "config.toml",
            "manifest": "manifest.jsonl",
            "vad_model": "vad.onnx",
        }
        other = Library(self.root, [], [], [self.manifest])
        other.profiles = self.library.profiles
        popen = subprocess.Popen

        def waiting_child(command, **kwargs):
            marker = Path(command[command.index("--output") + 1]).with_suffix(".ready")
            code = (
                "from pathlib import Path; import sys,time; "
                "Path(sys.argv[1]).parent.mkdir(parents=True,exist_ok=True); "
                "Path(sys.argv[1]).touch(); time.sleep(60)"
            )
            child = popen(
                [
                    "bash",
                    "-c",
                    'trap "exit 130" INT; "$@"',
                    "bash",
                    sys.executable,
                    "-c",
                    code,
                    str(marker),
                ],
                **kwargs,
            )
            self.addCleanup(
                lambda: child.poll() is None
                and (os.killpg(child.pid, signal.SIGKILL), child.wait(timeout=5))
            )
            deadline = time.monotonic() + 5
            while not marker.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(marker.exists())
            return child

        with patch("edge_asr.viewer.runs.subprocess.Popen", side_effect=waiting_child):
            first = self.library.launch("test", "a")
            self.assertEqual(self.library.catalog()["active"]["selection"], "a")
            with self.assertRaisesRegex(ValueError, "다른 청취 서버"):
                other.launch("test", "all")
            self.library.stop(first)
            self.assertIsNone(self.library.catalog()["active"])
            second = other.launch("test", "all")
            self.assertNotEqual(first, second)
            other.stop(second)
            with self.assertRaisesRegex(ValueError, "선택한 음원"):
                self.library.launch("test", "missing")
            third = other.launch("test", "all")
            other.stop(third)
        with patch("edge_asr.viewer.runs.subprocess.Popen", side_effect=OSError("fixture")):
            with self.assertRaises(OSError):
                self.library.launch("test", "all")
        with patch("edge_asr.viewer.runs.subprocess.Popen", side_effect=waiting_child):
            other.stop(other.launch("test", "all"))

    def test_collection_shares_wav_selection_and_uses_pinned_hailo_launcher(self):
        profile = self.root / "h0.toml"
        profile.write_text(
            'config = "configs/zipformer/b4-h0.toml"\n'
            'manifest = "manifest.jsonl"\n'
            'vad_model = "vad.onnx"\n'
            "zipformer_hailo = true\n"
            "[replay]\ngap_s = 0\n"
        )
        collection = self.root / "comparison.toml"
        collection.write_text(
            'allow_microphone = false\nprofiles = ["h0.toml"]\n'
            '[datasets.pilot]\ntitle = "pilot"\nmanifest = "manifest.jsonl"\ngap_s = 2\n'
            '[datasets.pilot.recordings]\n"CPU B0" = "run"\n'
            '[datasets.audit]\ntitle = "audit"\nmanifest = "manifest.jsonl"\ngap_s = 0\n'
            "live = false\n"
        )
        library = Library(self.root, [], [], [], collection=collection)
        catalog = library.catalog()
        self.assertEqual(catalog["datasets"][0]["sources"][0]["id"], "a")
        self.assertEqual(catalog["runs"][0]["title"], "CPU B0")
        self.assertFalse(catalog["allow_microphone"])
        self.assertFalse(catalog["datasets"][1]["live"])
        with self.assertRaisesRegex(ValueError, "완료한 기록"):
            library.launch("h0", "a", dataset="audit")
        with self.assertRaisesRegex(ValueError, "WAV"):
            library.launch("h0", "a", microphone={})
        with self.assertRaisesRegex(ValueError, "WAV"):
            library.launch("h0", "a", dataset="unknown")
        with (
            patch("edge_asr.viewer.runs.os.access", return_value=False),
            patch("edge_asr.viewer.launch.subprocess.run") as check,
        ):
            with self.assertRaisesRegex(ValueError, "Hailo 장치"):
                library.launch("h0", "a", dataset="pilot")
            check.assert_not_called()
        with (
            patch("edge_asr.viewer.runs.os.access", return_value=True),
            patch("edge_asr.viewer.launch.subprocess.run") as check,
            patch("edge_asr.viewer.runs.subprocess.Popen") as popen,
        ):
            check.return_value.returncode = 0
            popen.return_value.poll.return_value = None
            run_id = library.launch("h0", "a", dataset="pilot")
        self.assertEqual(check.call_args.args[0][-1], "--check")
        worker = popen.call_args.args[0]
        child = worker[worker.index("--") + 1 :]
        self.assertEqual(
            child[:2], ["bash", str(self.root / "experiments/zipformer_b3/replay-h0.sh")]
        )
        self.assertNotIn("--config", child)
        self.assertEqual(child[child.index("--gap-s") + 1], "2")
        self.assertEqual(library.catalog()["active"]["dataset"], "pilot")
        output = library.runs[run_id].path
        output.mkdir(parents=True)
        write_json(output / "worker.json", self.worker)
        again = Library(self.root, [], [], [], collection=collection)
        self.assertEqual(again.catalog()["runs"][-1]["id"], run_id)

    def test_cpu_wav_profile_runs_under_clock_guard_without_hailo(self):
        for config in ("cpu-efficient.toml", "b12a-native-160-int8.toml"):
            with self.subTest(config=config):
                self.library.profiles["cpu"] = {
                    "config": f"configs/zipformer/{config}",
                    "manifest": "manifest.jsonl",
                    "vad_model": "vad.onnx",
                    "cpu_max_khz": 1800000,
                    "replay": {"caption_runtime": "kiwi"},
                }
                with patch("edge_asr.viewer.runs.subprocess.Popen") as popen:
                    popen.return_value.poll.return_value = 0
                    self.library.launch("cpu", "a")
                command = popen.call_args.args[0]
                self.assertEqual(command[:2], ["env", "B5_CPU_MAX_KHZ=1800000"])
                self.assertIn("guarded", command)
                self.assertIn("2100", command)
                self.assertIn("--caption-runtime", command)
                self.assertNotIn("LD_PRELOAD", " ".join(command))

    def test_zipformer_microphone_keeps_caption_profile_and_capture_lock(self):
        self.library.microphone_profiles = ["cpu"]
        self.library.profiles["cpu"] = {
            "config": "configs/zipformer/cpu-efficient-blank025.toml",
            "manifest": "manifest.jsonl",
            "vad_model": "vad.onnx",
            "cpu_max_khz": 1500000,
            "replay": {
                "input_chunk_ms": 80,
                "native_result_on_decode": True,
                "caption_runtime": "kiwi",
                "caption_partial": "0.28",
                "compact_caption_log": True,
                "compact_decoder_log": True,
            },
        }
        mic = {"device": "plughw:CARD=Fixture,DEV=0", "seconds": 30}
        with (
            patch("edge_asr.microphone.devices", return_value=[{"id": mic["device"]}]),
            patch("edge_asr.viewer.runs.subprocess.Popen") as popen,
        ):
            popen.return_value.poll.return_value = None
            self.library.launch("cpu", "all", microphone=mic)
            with self.assertRaisesRegex(ValueError, "이미 준비 또는 실행"):
                self.library.launch("cpu", "all")
        command = popen.call_args.args[0]
        self.assertIn("B5_CPU_MAX_KHZ=1500000", command)
        self.assertIn("warn75-stop80", command)
        self.assertIn("--compact-caption-log", command)
        self.assertIn("--native-result-on-decode", command)
        self.assertNotIn("--compact-decoder-log", command)
        self.assertEqual(command[command.index("--input-chunk-ms") + 1], "80")

    def test_curated_picker_keeps_an_explicit_representative_and_separate_history(self):
        for name, worker in (
            ("run", self.worker),
            ("earlier", self.worker),
            ("failed", {**self.worker, "status": "failed"}),
            ("fast", {**self.worker, "input_pacing": "unpaced"}),
        ):
            folder = self.root / name
            folder.mkdir(exist_ok=True)
            write_json(folder / "worker.json", worker)
            write_jsonl(folder / "jobs.jsonl", [event(0, 0, 3200, 0.3, "가나다라")])
        collection = self.root / "curated.toml"
        collection.write_text(
            '[recording_models.edge]\ntitle = "운영"\n'
            '[datasets.pilot]\ntitle = "파일럿"\nmanifest = "manifest.jsonl"\n'
            "[datasets.pilot.recordings]\n"
            'official = "run"\nold = "earlier"\nfailed = "failed"\nfast = "fast"\n'
            '[datasets.pilot.listen_models]\nedge = ["official", "old", "failed", "fast"]\n'
            '[datasets.soak]\ntitle = "지속 시험"\nmanifest = "repeat.jsonl"\noptional = true\n'
        )
        library = Library(self.root, [], [], [], collection=collection)
        catalog = library.catalog()
        self.assertEqual(len(catalog["runs"]), 4)
        choice = catalog["datasets"][0]["recordings"]["edge"]
        self.assertEqual(choice["representative"]["id"], self.run.id)
        self.assertEqual([row["title"] for row in choice["history"]], ["old"])
        self.assertEqual(choice["history"][0]["pcm"], choice["representative"]["pcm"])
        self.assertEqual(choice["history"][0]["sources"], choice["representative"]["sources"])
        self.assertEqual([row["id"] for row in catalog["datasets"]], ["pilot"])

        (self.root / "repeat.jsonl").write_bytes((self.root / "manifest.jsonl").read_bytes())
        with_repeat = Library(self.root, [], [], [], collection=collection).catalog()
        self.assertEqual([row["id"] for row in with_repeat["datasets"]], ["pilot", "soak"])

        collection.write_text(
            collection.read_text().replace('"official", "old"', '"failed", "old"')
        )
        failed = Library(self.root, [], [], [], collection=collection).catalog()
        self.assertEqual(failed["datasets"][0]["recordings"], {})
        self.assertEqual(len(failed["runs"]), 4)

    def test_http_no_arbitrary_path_and_cross_origin_launch(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler(self.library))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}"
        for source in ASSETS.iterdir():
            target = "/" if source.name == "index.html" else "/" + source.name
            with self.subTest(asset=source.name), urlopen(url + target) as response:
                self.assertEqual(response.read(), source.read_bytes())
                if source.suffix in (".js", ".mjs"):
                    self.assertIn("javascript", response.headers["Content-Type"])
        with urlopen(url + "/api/state?id=" + self.run.id) as response:
            self.assertFalse(json.load(response)["can_stop"])
        with urlopen(url + "/api/clock") as response:
            value = json.load(response)
        self.assertLessEqual(value["received_s"], value["sent_s"])
        with self.assertRaises(HTTPError) as error:
            urlopen(url + "/../../pyproject.toml")
        self.assertEqual(error.exception.code, 404)
        request = Request(
            url + "/api/launch",
            data=b"{}",
            headers={"Content-Type": "application/json", "Origin": "https://unrelated.example"},
        )
        with self.assertRaises(HTTPError) as error:
            urlopen(request)
        self.assertEqual(error.exception.code, 403)

    def test_browser_microphone_requires_same_origin_start_and_run_token(self):
        self.library.allow_browser_microphone = True
        self.library.profiles["browser"] = {
            "config": "configs/zipformer/cpu-efficient-blank025.toml",
            "manifest": "manifest.jsonl",
            "vad_model": "vad.onnx",
            "replay": {"input_chunk_ms": 80},
        }
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler(self.library))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        origin = f"http://127.0.0.1:{server.server_port}"

        def post(path, data, *, source=origin, token=None):
            binary = isinstance(data, bytes)
            headers = {
                "Content-Type": "application/octet-stream" if binary else "application/json",
            }
            if source is not None:
                headers["Origin"] = source
            if token:
                headers["X-Microphone-Token"] = token
            request = Request(
                origin + path, data=data if binary else json.dumps(data).encode(), headers=headers
            )
            with urlopen(request) as response:
                return json.load(response)

        launch = {"profile": "browser", "microphone": {"source": "browser", "seconds": 30}}
        with patch("edge_asr.viewer.runs.subprocess.Popen") as popen:
            popen.return_value.poll.return_value = None
            with self.assertRaises(HTTPError) as blocked:
                post("/api/launch", launch, source=None)
            self.assertEqual(blocked.exception.code, 403)
            active = post("/api/launch", launch)
        run_id, token = active["id"], active["microphone_token"]
        self.assertNotIn(token, json.dumps(self.library.catalog()))
        output = self.library.runs[run_id].path
        output.mkdir(parents=True)
        write_json(output / "worker.json", {**self.worker, "status": "ready"})
        endpoint = f"/api/microphone?id={run_id}"
        packet = UPLOAD_HEADER.pack(0, 0.08) + bytes(FRAMES * 2)
        with BrowserInput(self.library.browser_input[1]):
            for source, secret, status in (
                (None, token, 403),
                (origin, "wrong", 403),
                (origin, token, 400),
            ):
                with self.subTest(status=status), self.assertRaises(HTTPError) as blocked:
                    post(endpoint, packet, source=source, token=secret)
                self.assertEqual(blocked.exception.code, status)
            post(
                "/api/start",
                {
                    "id": run_id,
                    "microphone_token": token,
                    "browser_capture": {
                        "context_rate": 48000,
                        "track_rate": 44100,
                        "clock_offset_s": 1,
                        "clock_rtt_s": 0.05,
                    },
                },
            )
            self.assertEqual(post(endpoint, packet, token=token)["frame"], 0)
            denial = "브라우저 마이크 권한을 허용한 뒤 다시 준비하세요."
            post("/api/stop", {"id": run_id, "microphone_token": token, "microphone_error": denial})
            self.assertEqual(
                json.loads((output / "viewer-finish.json").read_text())["error"], denial
            )
            popen.return_value.send_signal.assert_not_called()

    def test_optional_stage_fields_remain_unmeasured(self):
        self.assertEqual(compact_event(event(0, 0, 3200, 0.3, "전사"))["stages"], {})

    def test_start_gate_holds_input_before_clock_and_preserves_complete_frames(self):
        class Adapter:
            def start_stream(self):
                return self

            def accept_chunk(self, stream, samples):
                return "음성"

            def finish_stream(self, stream):
                return "음성"

        called = []
        directory = self.root / "stream"
        telemetry = {}

        def gate():
            self.assertNotIn("t0_monotonic_ns", telemetry)
            time.sleep(0.1)
            self.assertEqual((directory / "producer.jsonl").read_text(), "")
            called.append(time.perf_counter_ns())

        def started(t0):
            self.assertEqual(t0, telemetry["t0_monotonic_ns"])
            self.assertGreaterEqual(t0, called[0])

        run_paced(
            Adapter(),
            Audio(array("f", [0.2] * 3200), 16000, "fixture"),
            {"chunk_ms": 100, "queue_capacity_chunks": 10, "drain_timeout_s": 2},
            directory,
            telemetry,
            start_gate=gate,
            on_start=started,
        )
        self.assertTrue(telemetry["complete"])
        self.assertEqual(telemetry["processed_chunks"], 2)


if __name__ == "__main__":
    unittest.main()
