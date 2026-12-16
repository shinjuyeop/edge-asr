"""실제 모델 없는 연속 입력·인과성·유한 큐·부분/확정 지연 계약 검사."""

import json
import tempfile
import time
import unittest
from array import array
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from edge_asr.artifacts import digest
from edge_asr.dataset import float_digest, load_audio, prepare_track, write_wav
from edge_asr.qwen.realtime.session import CaptionSession
from edge_asr.qwen.realtime.worker import DecodeWorker
from edge_asr.replay import (
    argument_parser,
    collect_completed_metrics,
    microphone_metadata,
    prepare_warmup,
    run,
)
from edge_asr.streaming import run_paced
from edge_asr.vad_probability import BoundedProbabilityVad


class Probability:
    def reset(self):
        pass

    def __call__(self, samples):
        return 1.0 if any(samples) else 0.0


class Adapter:
    last_result_metadata = None

    def __init__(self):
        self.entered, self.release = Event(), Event()
        self.calls = []

    def transcribe(self, audio):
        self.calls.append(list(audio.samples))
        self.entered.set()
        if not self.release.wait(3):
            raise TimeoutError("fixture wait")
        return "전사"


class RealtimeTests(unittest.TestCase):
    def test_runner_takes_completion_metrics_before_close_and_failure_snapshot_after_close(self):
        root = Path(__file__).resolve().parents[2]
        for interrupted in (False, True):
            with self.subTest(interrupted=interrupted), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary)
                wav, manifest, vad_model = (
                    directory / name for name in ("a.wav", "input.jsonl", "vad.onnx")
                )
                write_wav(wav, [1000] * 1600)
                manifest.write_text(
                    json.dumps(
                        {
                            "id": "a",
                            "reference": "가",
                            "audio_path": str(wav),
                            "audio_sha256": digest(wav),
                        }
                    )
                )
                vad_model.write_bytes(b"fixture")
                adapter = SimpleNamespace(
                    model_files={},
                    metadata={},
                    load=Mock(),
                    transcribe=Mock(return_value="가"),
                    close=Mock(),
                )
                session = SimpleNamespace(
                    pipeline=SimpleNamespace(metadata=lambda: {"closed": closed}),
                    results=[],
                    segments=[],
                    skipped=[],
                    scheduler_stats={},
                    token_timings={},
                    worker=SimpleNamespace(
                        queue_peak=0, thread=SimpleNamespace(is_alive=lambda: False)
                    ),
                    accept_at=Mock(),
                )
                closed = False

                def close():
                    nonlocal closed
                    closed = True
                    session.results = [{"status": "cancelled", "kind": "partial"}]
                    session.scheduler_stats = {"closed": True}
                    session.token_timings = {1: {"first_visible_published_s": 99}}

                session.close = close

                def replay(*args, **kwargs):
                    if interrupted:
                        raise RuntimeError("fixture input interruption")
                    return ""

                with (
                    patch("edge_asr.replay.limits_verified", return_value=True),
                    patch("edge_asr.replay.CaptionSession", return_value=session),
                    patch("edge_asr.replay.run_paced", side_effect=replay),
                ):
                    info = run(
                        root,
                        root / "configs/gguf.toml",
                        manifest,
                        directory / "run",
                        vad_model,
                        adapter_factory=lambda *_: adapter,
                        vad_factory=lambda _: BoundedProbabilityVad(Probability()),
                        gap_s=0,
                    )
                self.assertTrue(closed)
                self.assertEqual(info["results"], session.results)
                self.assertEqual(info["pipeline"], {"closed": True})
                self.assertEqual(info["partial_scheduler"], {"closed": True})
                self.assertEqual(info["token_timings"], [{"first_visible_published_s": 99}])
                adapter.close.assert_called_once()
                if interrupted:
                    self.assertEqual(info["status"], "failed")
                    self.assertNotIn("cancelled_calls", info)
                    self.assertNotIn("final_transcript_score", info)
                else:
                    self.assertEqual(info["status"], "completed")
                    self.assertEqual(info["cancelled_calls"], 0)
                    self.assertIsNone(info["first_visible_caption_from_track_start_s"])
                    self.assertEqual(info["final_transcript_score"]["cer"], 1)

    def test_completed_metrics_keep_failed_cancelled_and_hidden_attempts_in_denominators(self):
        def result(job, kind, status, at, displayed=True, **extra):
            return {
                "type": "result",
                "job_id": job,
                "segment_id": 0,
                "kind": kind,
                "status": status,
                "displayed": displayed,
                "start_frame": 0,
                "end_frame": 32000,
                "published_s": at,
                "queue_wait_s": job + 1,
                "hypothesis": "가나" if status == "success" else None,
                **extra,
            }

        for status, failed, cancelled, median in (
            ("success", 0, 0, 2),
            ("failed", 1, 0, 2),
            ("cancelled", 0, 1, 2),
        ):
            with self.subTest(status=status):
                rows = [
                    result(0, "partial", "success", 1),
                    result(
                        1,
                        "partial",
                        status,
                        2,
                        False,
                        failure_kind="empty_partial" if failed else None,
                        adapter_result={"native_result": {"first_generated_token_s": 0.25}},
                    ),
                    result(
                        2,
                        "final",
                        "failed" if failed else "success",
                        5,
                        False,
                        adapter_result={"native_result": {"first_generated_token_s": 0.5}},
                    ),
                ]
                session = SimpleNamespace(
                    results=rows,
                    skipped=[],
                    segments=[{"owned_start_frame": 0, "owned_end_frame": 32000}],
                    token_timings={1: {"first_visible_published_s": 0.8}},
                )
                events = [{"type": "submitted"}] * 3 + [{"type": "coalesced"}] + rows
                hypothesis = "" if failed else "가나"
                summary = {}
                collect_completed_metrics(
                    summary,
                    session,
                    events,
                    [{"reference": "가나다라"}],
                    hypothesis,
                    token_stream=True,
                )
                self.assertEqual(summary["failed_calls"], failed * 2)
                self.assertEqual(summary["cancelled_calls"], cancelled)
                self.assertEqual(summary["empty_partial_calls"], failed)
                self.assertEqual(summary["final_count"], 1)
                self.assertEqual(summary["partial_count"], 1)
                self.assertEqual(summary["status"], "failed" if failed else "completed")
                self.assertEqual(summary["final_transcript_score"]["reference_characters"], 4)
                self.assertEqual(summary["final_transcript_score"]["cer"], 1 if failed else 0.5)
                self.assertEqual(
                    summary["inference_queue_wait_s"],
                    {"n": 3, "mean": 2, "p50": median, "p95": 3, "max": 3},
                )
                self.assertEqual(
                    summary["final_from_owned_end_s"],
                    {"n": 1, "mean": 3, "p50": None, "p95": None, "max": 3},
                )
                self.assertEqual(
                    summary["engine_ttft_s"],
                    {"n": 2, "mean": 0.375, "p50": 0.25, "p95": 0.5, "max": 0.5},
                )
                self.assertEqual(summary["first_caption_from_track_start_s"], 1)
                self.assertEqual(summary["first_partial_from_track_start_s"], 1)
                self.assertEqual(summary["first_visible_caption_from_track_start_s"], 0.8)
                self.assertEqual(summary["submitted_requests"], 3)
                self.assertEqual(summary["coalesced_partial_requests"], 1)
                self.assertEqual(summary["caption_stability"]["failed_results"], failed * 2)
                self.assertEqual(summary["caption_stability"]["cancelled_results"], cancelled)
                unscored = {}
                collect_completed_metrics(
                    unscored, session, events, [{"reference": ""}], hypothesis
                )
                self.assertIsNone(unscored["final_transcript_score"])
                rows[1]["adapter_result"]["native_result"] = "invalid metadata"
                interrupted = {}
                with self.assertRaises(AttributeError):
                    collect_completed_metrics(
                        interrupted, session, events, [{"reference": "가"}], hypothesis
                    )
                self.assertEqual(interrupted["failed_calls"], failed * 2)
                self.assertEqual(interrupted["cancelled_calls"], cancelled)
                self.assertNotIn("final_transcript_score", interrupted)

    def test_cli_accepts_early_first_request_without_changing_followup_or_default(self):
        parser = argument_parser()
        required = ["--manifest", "input.jsonl", "--output", "new-run"]
        default = parser.parse_args(required)
        self.assertFalse(default.protect_short_followup)
        self.assertTrue(
            parser.parse_args([*required, "--protect-short-followup"]).protect_short_followup
        )
        self.assertEqual(default.partial_after_s, 2)
        for value in ("0.6", "0.8", "1", "2", "3"):
            with self.subTest(value=value):
                args = parser.parse_args([*required, "--partial-after-s", value])
                self.assertEqual(args.partial_after_s, float(value))
                self.assertEqual(args.partial_interval_s, default.partial_interval_s)
                self.assertEqual(args.partial_min_new_s, default.partial_min_new_s)
                self.assertEqual(args.partial_mode, default.partial_mode)
        for value in ("0", "-1", "0.2", "nan", "inf"):
            with self.subTest(value=value), patch("sys.stderr"), self.assertRaises(SystemExit):
                parser.parse_args([*required, "--partial-after-s", value])

    def test_unknown_microphone_length_flushes_exact_received_frames(self):
        adapter, events = Adapter(), []
        adapter.release.set()
        session = CaptionSession(
            adapter,
            BoundedProbabilityVad(Probability()),
            None,
            events.append,
            {"t0_monotonic_ns": time.perf_counter_ns()},
            partials=False,
        )
        try:
            pcm = array("f", [0.25] * 5200)
            for start in range(0, len(pcm), 1600):
                end = min(start + 1600, len(pcm))
                session.accept_at(session, pcm[start:end], start, end)
            self.assertEqual(session.finish_stream(session), "전사")
            finals = [r for r in session.results if r["kind"] == "final"]
            self.assertEqual(finals[0]["end_frame"], 5200)
            self.assertEqual(adapter.calls, [list(pcm)])
        finally:
            session.close()

    def test_scaled_audio_cost_is_optional_and_preserves_non_audio_work(self):
        required = ["--manifest", "input.jsonl", "--output", "new-run"]
        parser = argument_parser()
        self.assertEqual(parser.parse_args(required).partial_cost_model, "total")
        self.assertEqual(
            parser.parse_args(
                [*required, "--partial-cost-model", "audio_scaled"]
            ).partial_cost_model,
            "audio_scaled",
        )
        worker = DecodeWorker(None, lambda event: None)
        try:
            with worker.condition:
                worker.costs["partial"].extend(((16000, 1.0, 0.25), (32000, 1.4, 0.5)))
            shorter = worker.estimate_cost("partial", 16000, model="audio_scaled")
            self.assertAlmostEqual(shorter, 1.38)
            self.assertLess(shorter, worker.estimate_cost("partial", 16000, model="audio"))
            # 생성 등 나머지 비용과 20% 여유는 짧은 입력에서도 유지한다.
            self.assertGreaterEqual(
                worker.estimate_cost("partial", 320, model="audio_scaled"), (1.4 - 0.5) * 1.2
            )
            for frames in (32000, 48000):
                self.assertEqual(
                    worker.estimate_cost("partial", frames, model="audio_scaled"),
                    worker.estimate_cost("partial", frames, model="audio"),
                )
            with worker.condition:
                worker.costs["partial"].append((16000, 1.0, None))
            self.assertEqual(
                worker.estimate_cost("partial", 16000, model="audio_scaled"),
                worker.estimate_cost("partial", 16000),
            )
        finally:
            worker.finish(2)

    def test_prefix_replay_keeps_caption_until_correction_and_terminal_failure_clears_it(self):
        class Streaming(Adapter):
            supports_token_stream = True

            def __init__(self, fail):
                super().__init__()
                self.fail, self.count = fail, 0
                self.corrected, self.finish = Event(), Event()

            def transcribe_stream(self, audio, emit):
                self.count += 1

                def token(text, index):
                    emit({"hypothesis": text, "token_index": index, "native_elapsed_s": index})

                if self.count == 1:
                    token("가나다라", 1)
                    return "가나다라"
                token("가", 1)
                self.entered.set()
                if not self.release.wait(3):
                    raise TimeoutError("fixture prefix hold")
                token("가나마", 2)
                self.corrected.set()
                if not self.finish.wait(3):
                    raise TimeoutError("fixture correction")
                if self.fail:
                    raise ValueError("fixture failed final")
                token("가나마바", 3)
                return "가나마바"

        for fail in (False, True):
            with self.subTest(fail=fail):
                adapter, events, partial_done = Streaming(fail), [], Event()

                def record(row):
                    events.append(row)
                    if row["type"] == "result" and row["kind"] == "partial":
                        partial_done.set()

                session = CaptionSession(
                    adapter,
                    BoundedProbabilityVad(Probability()),
                    16000,
                    record,
                    {"t0_monotonic_ns": time.perf_counter_ns()},
                    token_stream=True,
                )
                try:
                    pcm = array("f", [0.25] * 3200)
                    session.accept_at(session, pcm[:1600], 0, 1600)
                    session.accept_at(session, pcm[1600:], 1600, 3200)
                    session._offer("partial", 0, 0, 1600, pcm[:1600])
                    self.assertTrue(partial_done.wait(2))
                    session._offer("final", 0, 0, 3200, pcm)
                    self.assertTrue(adapter.entered.wait(2))
                    self.assertEqual(session.text(), "가나다라")
                    held = [r for r in events if r.get("prefix_replay_suppressed")]
                    self.assertEqual(len(held), 1)
                    self.assertFalse(held[0]["displayed"])
                    adapter.release.set()
                    self.assertTrue(adapter.corrected.wait(2))
                    self.assertEqual(session.text(), "가나마")
                    adapter.finish.set()
                    session.worker.finish(3)
                    self.assertEqual(session.text(final_only=True), "" if fail else "가나마바")
                    self.assertIsNone(session.partial)
                    self.assertEqual(session.results[-1]["status"], "failed" if fail else "success")
                finally:
                    adapter.release.set()
                    adapter.finish.set()
                    session.close()

    def test_first_partial_delay_is_independent_of_later_update_interval(self):
        adapter, events = Adapter(), []
        adapter.release.set()
        session = CaptionSession(
            adapter,
            BoundedProbabilityVad(Probability()),
            16000,
            events.append,
            {"t0_monotonic_ns": time.perf_counter_ns()},
            partial_after_s=0.2,
            partial_interval_s=0.4,
        )
        try:
            for start in range(0, 16000, 1600):
                session.accept_at(session, array("f", [0.25] * 1600), start, start + 1600)
            session.finish_stream(session)
            submitted = [e for e in events if e["type"] == "submitted" and e["kind"] == "partial"]
            self.assertTrue(submitted)
            first = submitted[0]
            self.assertGreaterEqual((first["end_frame"] - first["start_frame"]) / 16000, 0.2)
            self.assertLess((first["end_frame"] - first["start_frame"]) / 16000, 0.3)
            for a, b in zip(submitted, submitted[1:]):
                self.assertGreaterEqual((b["end_frame"] - a["end_frame"]) / 16000, 0.4)
        finally:
            session.close()

    def test_onset_context_preserves_payload_coordinates_and_real_repetitions(self):
        adapter, events = Adapter(), []
        adapter.release.set()
        signal = array("f", [0.0] * 8000 + [0.5] * 8000 + [0.0] * 14400 + [0.5] * 8000)
        session = CaptionSession(
            adapter,
            BoundedProbabilityVad(Probability()),
            len(signal),
            events.append,
            {"t0_monotonic_ns": time.perf_counter_ns()},
            onset_context_s=0.2,
            partials=False,
        )
        try:
            for start in range(0, len(signal), 1600):
                end = min(start + 1600, len(signal))
                session.accept_at(session, signal[start:end], start, end)
            self.assertEqual(session.finish_stream(session), "전사 전사")
            self.assertEqual(len(session.segments), 2)
            jobs = [e for e in events if e["type"] == "submitted"]
            previous_end = 0
            for job, segment, pcm in zip(jobs, session.segments, adapter.calls, strict=True):
                self.assertEqual(job["owned_start_frame"], segment["owned_start_frame"])
                self.assertEqual(job["start_frame"], segment["context_start_frame"])
                self.assertGreaterEqual(job["start_frame"], previous_end)
                self.assertLess(job["start_frame"], job["owned_start_frame"])
                self.assertEqual(pcm, list(signal[job["start_frame"] : job["end_frame"]]))
                previous_end = job["end_frame"]
        finally:
            session.close()

    def test_partial_control_preserves_final_pcm_and_segmentation(self):
        payloads, segments = [], []
        for partials, mode, policy in (
            (True, "fixed", "recent"),
            (False, "fixed", "recent"),
            (True, "adaptive", "recent"),
            (True, "adaptive", "budgeted"),
        ):
            adapter, events = Adapter(), []
            adapter.release.set()
            session = CaptionSession(
                adapter,
                BoundedProbabilityVad(Probability()),
                16000,
                events.append,
                {"t0_monotonic_ns": time.perf_counter_ns()},
                partial_after_s=0.2,
                partial_interval_s=0.2,
                partials=partials,
                partial_mode=mode,
                adaptive_policy=policy,
            )
            try:
                for start in range(0, 16000, 1600):
                    session.accept_at(session, array("f", [0.25] * 1600), start, start + 1600)
                session.finish_stream(session)
                finals = [e for e in events if e["type"] == "submitted" and e["kind"] == "final"]
                payloads.append([e["payload_float32_sha256"] for e in finals])
                segments.append(
                    [(s["owned_start_frame"], s["owned_end_frame"]) for s in session.segments]
                )
                if not partials:
                    self.assertFalse(any(e.get("kind") == "partial" for e in events))
            finally:
                session.close()
        self.assertEqual(payloads[0], payloads[1])
        self.assertEqual(payloads[0], payloads[2])
        self.assertEqual(payloads[0], payloads[3])
        self.assertEqual(segments[0], segments[1])
        self.assertEqual(segments[0], segments[2])
        self.assertEqual(segments[0], segments[3])

    def test_idle_only_submission_does_not_queue_behind_active_or_final_work(self):
        adapter, events = Adapter(), []
        worker = DecodeWorker(adapter, events.append)
        try:
            pcm = array("f", [0.25] * 1600)
            self.assertTrue(worker.submit("partial", 0, 0, 1600, pcm, 1600, only_if_idle=True))
            self.assertTrue(adapter.entered.wait(1))
            self.assertFalse(worker.availability()[0])
            self.assertFalse(worker.submit("partial", 0, 0, 1600, pcm, 1600, only_if_idle=True))
            worker.submit("final", 0, 0, 1600, pcm, 1600)
            self.assertFalse(worker.submit("partial", 1, 1600, 3200, pcm, 3200, only_if_idle=True))
            adapter.release.set()
            worker.finish(2)
            results = [e for e in events if e["type"] == "result"]
            self.assertEqual(
                [(e["job_id"], e["kind"]) for e in results], [(0, "partial"), (1, "final")]
            )
            self.assertGreater(worker.availability()[1], 0)
            partial_estimate = worker.estimate_cost("partial", 3200)
            self.assertGreater(partial_estimate, 0)
            with worker.condition:
                worker.costs["final"].append((1600, 100, None))
            self.assertEqual(worker.estimate_cost("partial", 3200), partial_estimate)
            self.assertGreater(worker.estimate_cost("final", 3200), partial_estimate)
            with worker.condition:
                worker.costs["final"].clear()
                worker.costs["final"].extend(((80000, 2, None), (1600, 0.5, None)))
            self.assertLess(worker.estimate_cost("final", 80000), 3)
            self.assertEqual(worker.estimate_cost("partial", 3200), partial_estimate)
        finally:
            adapter.release.set()
            worker.abort()

    def test_audio_cost_scales_paired_stages_and_falls_back_for_missing_measurements(self):
        worker = DecodeWorker(Adapter(), lambda e: None)
        try:
            self.assertIsNone(worker.estimate_cost("partial", 16000, model="audio"))
            with worker.condition:
                worker.costs["partial"].extend(((16000, 1.0, 0.25), (32000, 1.4, 0.5)))
                worker.costs["final"].append((80000, 100, 50))
            self.assertAlmostEqual(worker.estimate_cost("partial", 48000), 2.52)
            self.assertAlmostEqual(worker.estimate_cost("partial", 48000, model="audio"), 1.98)
            self.assertAlmostEqual(worker.estimate_cost("partial", 16000, model="audio"), 1.68)
            with worker.condition:
                worker.costs["partial"].append((16000, 1.0, None))
            self.assertEqual(
                worker.estimate_cost("partial", 48000, model="audio"),
                worker.estimate_cost("partial", 48000),
            )
            with self.assertRaises(ValueError):
                worker.estimate_cost("partial", 16000, model="unknown")
        finally:
            worker.abort()

    def test_audio_measurements_require_success_and_finite_consistent_native_timings(self):
        for stages, fail, valid in (
            ({"audio_encode_s": 0.001, "audio_embedding_eval_s": 0.002}, False, True),
            ({"audio_encode_s": 0.001}, False, False),
            ({"audio_encode_s": float("nan"), "audio_embedding_eval_s": 0}, False, False),
            ({"audio_encode_s": -0.001, "audio_embedding_eval_s": 0}, False, False),
            ({"audio_encode_s": 10, "audio_embedding_eval_s": 10}, False, False),
            ({"audio_encode_s": 0.001, "audio_embedding_eval_s": 0.002}, True, False),
        ):
            entered = Event()

            class MeasuredAdapter:
                last_result_metadata = {"native_result": stages}

                def transcribe(self, audio):
                    entered.set()
                    time.sleep(0.01)
                    if fail:
                        raise RuntimeError("fixture failure with stale metadata")
                    return "전사"

            with self.subTest(stages=stages, fail=fail):
                worker = DecodeWorker(MeasuredAdapter(), lambda e: None)
                try:
                    pcm = array("f", [0.25] * 1600)
                    worker.submit("partial", 0, 0, 1600, pcm, 1600)
                    self.assertTrue(entered.wait(1))
                    worker.finish(2)
                    _, cost, audio = worker.costs["partial"][0]
                    self.assertEqual(audio is not None, valid)
                    expected = (cost + 0.003) * 1.2 if valid else cost * 2 * 1.2
                    self.assertAlmostEqual(
                        worker.estimate_cost("partial", 3200, model="audio"), expected
                    )
                finally:
                    worker.abort()

    def test_adaptive_uses_latest_audio_after_busy_and_reserves_time_for_final(self):
        adapter, events = Adapter(), []
        session = CaptionSession(
            adapter,
            BoundedProbabilityVad(Probability()),
            32000,
            events.append,
            {"t0_monotonic_ns": time.perf_counter_ns()},
            partial_after_s=0.2,
            partial_interval_s=4,
            partial_mode="adaptive",
            partial_min_new_s=0.1,
            partial_tail_margin_s=0.2,
            max_segment_s=3,
        )

        def feed(start, end):
            for pos in range(start, end, 1600):
                session.accept_at(session, array("f", [0.25] * 1600), pos, pos + 1600)

        def wait_idle():
            deadline = time.monotonic() + 2
            while not session.worker.availability()[0] and time.monotonic() < deadline:
                time.sleep(0.001)
            self.assertTrue(session.worker.availability()[0])

        try:
            feed(0, 4800)
            self.assertTrue(adapter.entered.wait(1))
            feed(4800, 12800)
            partials = [e for e in events if e["type"] == "submitted" and e["kind"] == "partial"]
            self.assertEqual(len(partials), 1)
            self.assertGreater(session.scheduler_stats["decisions"].get("busy", 0), 0)
            adapter.release.set()
            wait_idle()
            feed(12800, 14400)
            wait_idle()
            partials = [e for e in events if e["type"] == "submitted" and e["kind"] == "partial"]
            self.assertEqual(len(partials), 2)
            self.assertGreaterEqual(partials[-1]["end_frame"], 12800)
            self.assertLessEqual(partials[-1]["end_frame"], 14400)
            with session.worker.condition:
                session.worker.last_inference_s = 3
            feed(14400, 16000)
            self.assertEqual(events[-1]["reason"], "near_final")
            feed(16000, 32000)
            session.finish_stream(session)
            self.assertTrue(any(e["type"] == "result" and e["kind"] == "final" for e in events))
        finally:
            adapter.release.set()
            session.close()

    def test_adaptive_rejects_ambiguous_or_invalid_limits(self):
        for settings in (
            {"partial_mode": "unknown"},
            {"partial_mode": "adaptive", "partial_followup_s": 2},
            {"partial_min_new_s": 0},
            {"partial_min_new_s": float("nan")},
            {"partial_tail_margin_s": -1},
            {"partial_tail_margin_s": float("inf")},
            {"adaptive_policy": "unknown"},
            {"adaptive_policy": "budgeted"},
            {"partial_cost_model": "unknown"},
            {"partial_cost_model": "audio"},
            {"partial_budget_s": 0},
            {"partial_budget_s": float("inf")},
            {"partial_max_calls": 0},
            {"partial_max_calls": True},
            {"protect_short_followup": True},
            {"protect_short_followup": "true"},
            {
                "partial_mode": "adaptive",
                "adaptive_policy": "budgeted",
                "partials": False,
                "protect_short_followup": True,
            },
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                CaptionSession(None, None, 1, None, {}, **settings)

    def test_budgeted_first_request_survives_busy_and_large_previous_final_cost(self):
        adapter, events = Adapter(), []
        session = CaptionSession(
            adapter,
            BoundedProbabilityVad(Probability()),
            56000,
            events.append,
            {"t0_monotonic_ns": time.perf_counter_ns()},
            partial_after_s=0.2,
            partial_mode="adaptive",
            adaptive_policy="budgeted",
            max_segment_s=3,
        )
        try:
            with session.worker.condition:
                session.worker.last_inference_s = 100
            for pos in range(0, 4800, 1600):
                session.accept_at(session, array("f", [0.25] * 1600), pos, pos + 1600)
            self.assertTrue(adapter.entered.wait(1))
            for pos in range(4800, 54400, 1600):
                session.accept_at(session, array("f", [0.25] * 1600), pos, pos + 1600)
            submitted = [e for e in events if e["type"] == "submitted" and e["kind"] == "partial"]
            self.assertEqual([e["segment_id"] for e in submitted], [0, 1])
            self.assertEqual(session.scheduler_stats["decisions"]["first_offered"], 2)
            adapter.release.set()
            session.accept_at(session, array("f", [0.25] * 1600), 54400, 56000)
            session.finish_stream(session)
        finally:
            adapter.release.set()
            session.close()

    def test_budgeted_followups_respect_cost_and_call_limits(self):
        for budget, expected, cost_model in (
            (2.5, 2, "total"),
            (1e-12, 1, "total"),
            (2.5, 2, "audio"),
            (2.5, 2, "audio_scaled"),
        ):
            adapter, events = Adapter(), []
            adapter.release.set()
            session = CaptionSession(
                adapter,
                BoundedProbabilityVad(Probability()),
                32000,
                events.append,
                {"t0_monotonic_ns": time.perf_counter_ns()},
                partial_after_s=0.2,
                partial_mode="adaptive",
                adaptive_policy="budgeted",
                partial_cost_model=cost_model,
                partial_min_new_s=0.1,
                partial_budget_s=budget,
                partial_max_calls=2,
                max_segment_s=3,
            )
            try:
                for pos in range(0, 32000, 1600):
                    session.accept_at(session, array("f", [0.25] * 1600), pos, pos + 1600)
                    deadline = time.monotonic() + 2
                    while not session.worker.availability()[0] and time.monotonic() < deadline:
                        time.sleep(0.001)
                session.finish_stream(session)
                partials = [
                    e for e in events if e["type"] == "submitted" and e["kind"] == "partial"
                ]
                self.assertEqual(len(partials), expected)
                reason = "call_budget" if expected == 2 else "cost_budget"
                self.assertGreater(session.scheduler_stats["decisions"].get(reason, 0), 0)
                self.assertTrue(any(e["type"] == "result" and e["kind"] == "final" for e in events))
            finally:
                session.close()

    def test_short_followup_is_selective_bounded_and_preserves_final_pcm(self):
        class TextAdapter(Adapter):
            def transcribe(self, audio):
                super().transcribe(audio)
                return text

        signatures = []
        for enabled, text, expected in (
            (False, "가 나 다!", 1),
            (True, "가 나 다!", 2),
            (True, ".", 2),
            (True, "가나다라", 1),
            (True, "1234", 1),
            (True, "", 1),
        ):
            adapter, events = TextAdapter(), []
            adapter.release.set()
            session = CaptionSession(
                adapter,
                BoundedProbabilityVad(Probability()),
                96000,
                events.append,
                {"t0_monotonic_ns": time.perf_counter_ns()},
                partial_after_s=0.2,
                partial_mode="adaptive",
                adaptive_policy="budgeted",
                partial_min_new_s=0.2,
                partial_budget_s=1e-12,
                partial_max_calls=2,
                max_segment_s=3,
                protect_short_followup=enabled,
            )
            try:
                for pos in range(0, 96000, 1600):
                    session.accept_at(session, array("f", [0.25] * 1600), pos, pos + 1600)
                    deadline = time.monotonic() + 2
                    while not session.worker.availability()[0] and time.monotonic() < deadline:
                        time.sleep(0.001)
                    self.assertTrue(session.worker.availability()[0])
                session.finish_stream(session)
                for segment in (0, 1):
                    requests = [
                        e
                        for e in events
                        if e["type"] == "submitted"
                        and e["kind"] == "partial"
                        and e["segment_id"] == segment
                    ]
                    self.assertEqual(len(requests), expected, (enabled, text, segment))
                overrides = [e for e in events if e.get("short_followup_budget_override")]
                self.assertEqual(len(overrides), 2 if expected == 2 else 0)
                self.assertTrue(all(e["reason"] == "offered" for e in overrides))
                signatures.append(
                    [
                        (r["start_frame"], r["end_frame"], r["payload_float32_sha256"])
                        for r in session.results
                        if r["kind"] == "final"
                    ]
                )
            finally:
                session.close()
        self.assertTrue(all(s == signatures[0] for s in signatures))

    def test_short_followup_keeps_tail_margin_and_call_limit(self):
        for max_calls, cost, expected_reason in ((1, 0.1, "call_budget"), (2, 10, "near_final")):
            adapter, events = Adapter(), []
            adapter.release.set()
            session = CaptionSession(
                adapter,
                BoundedProbabilityVad(Probability()),
                16000,
                events.append,
                {"t0_monotonic_ns": time.perf_counter_ns()},
                partial_after_s=0.2,
                partial_mode="adaptive",
                adaptive_policy="budgeted",
                partial_min_new_s=0.1,
                partial_budget_s=1e-12,
                partial_max_calls=max_calls,
                max_segment_s=3,
                protect_short_followup=True,
            )
            try:
                with patch.object(session.worker, "estimate_cost", return_value=cost):
                    for pos in range(0, 16000, 1600):
                        session.accept_at(session, array("f", [0.25] * 1600), pos, pos + 1600)
                        deadline = time.monotonic() + 2
                        while not session.worker.availability()[0] and time.monotonic() < deadline:
                            time.sleep(0.001)
                    session.finish_stream(session)
                self.assertEqual(
                    sum(e["type"] == "submitted" and e["kind"] == "partial" for e in events), 1
                )
                self.assertGreater(session.scheduler_stats["decisions"].get(expected_reason, 0), 0)
                self.assertFalse(any(e.get("short_followup_budget_override") for e in events))
            finally:
                session.close()

    def test_long_final_history_does_not_double_reserve_followup_headroom(self):
        adapter, events = Adapter(), []
        adapter.release.set()
        session = CaptionSession(
            adapter,
            BoundedProbabilityVad(Probability()),
            16000,
            events.append,
            {"t0_monotonic_ns": time.perf_counter_ns()},
            partial_after_s=0.2,
            partial_mode="adaptive",
            adaptive_policy="budgeted",
            partial_min_new_s=0.1,
            partial_budget_s=1,
            max_segment_s=3,
        )
        try:
            for pos in range(0, 4800, 1600):
                session.accept_at(session, array("f", [0.25] * 1600), pos, pos + 1600)
            deadline = time.monotonic() + 2
            while not session.worker.availability()[0] and time.monotonic() < deadline:
                time.sleep(0.001)
            self.assertTrue(session.worker.availability()[0])
            with session.worker.condition:
                session.worker.costs["partial"].append((3200, 0.1, None))
                session.worker.costs["final"].append((48000, 10, None))
            session.accept_at(session, array("f", [0.25] * 1600), 4800, 6400)
            partials = [e for e in events if e["type"] == "submitted" and e["kind"] == "partial"]
            self.assertEqual(len(partials), 2)
            for pos in range(6400, 16000, 1600):
                session.accept_at(session, array("f", [0.25] * 1600), pos, pos + 1600)
            session.finish_stream(session)
        finally:
            session.close()

    def test_early_followup_resets_each_segment_and_preserves_final_pcm(self):
        signatures, schedules = [], []
        for followup in (None, 0.4, 0.2):
            adapter, events = Adapter(), []
            adapter.release.set()
            session = CaptionSession(
                adapter,
                BoundedProbabilityVad(Probability()),
                104000,
                events.append,
                {"t0_monotonic_ns": time.perf_counter_ns()},
                partial_after_s=0.2,
                partial_interval_s=0.4,
                partial_followup_s=followup,
                max_segment_s=3,
            )
            try:
                for start in range(0, 104000, 1600):
                    session.accept_at(session, array("f", [0.25] * 1600), start, start + 1600)
                session.finish_stream(session)
                submitted = [e for e in events if e["type"] == "submitted"]
                signatures.append(
                    [
                        (e["start_frame"], e["end_frame"], e["payload_float32_sha256"])
                        for e in submitted
                        if e["kind"] == "final"
                    ]
                )
                partials = [e for e in submitted if e["kind"] == "partial"]
                schedules.append([(e["start_frame"], e["end_frame"]) for e in partials])
                for segment in sorted({e["segment_id"] for e in partials})[:2]:
                    group = [e for e in partials if e["segment_id"] == segment]
                    first = (group[0]["end_frame"] - group[0]["start_frame"]) / 16000
                    self.assertTrue(0.2 <= first < 0.3)
                    for index, (a, b) in enumerate(zip(group, group[1:])):
                        gap = (b["end_frame"] - a["end_frame"]) / 16000
                        expected = followup if index == 0 and followup is not None else 0.4
                        self.assertTrue(expected <= gap < expected + 0.1)
                    self.assertGreaterEqual(len(group), 3 if followup == 0.2 else 2)
            finally:
                session.close()
        self.assertEqual(signatures[0], signatures[1])
        self.assertEqual(signatures[0], signatures[2])
        self.assertEqual(schedules[0], schedules[1])
        self.assertNotEqual(schedules[0], schedules[2])

    def test_followup_rejects_nonpositive_or_nonfinite_interval(self):
        for value in (0, -1, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "첫 후속"):
                CaptionSession(None, None, 1, None, {}, partial_followup_s=value)

    def test_zero_policy_records_silence_and_keeps_one_lsb_audio(self):
        class AlwaysSpeech(Probability):
            def __call__(self, samples):
                return 1.0

        for value in (0.0, 1 / 32768):
            adapter, events = Adapter(), []
            adapter.release.set()
            session = CaptionSession(
                adapter,
                BoundedProbabilityVad(AlwaysSpeech()),
                16000,
                events.append,
                {"t0_monotonic_ns": time.perf_counter_ns()},
                partials=False,
                silence_policy="skip-zero",
            )
            try:
                for start in range(0, 16000, 1600):
                    session.accept_at(session, array("f", [value] * 1600), start, start + 1600)
                text = session.finish_stream(session)
                self.assertEqual(bool(session.skipped), value == 0)
                self.assertEqual(bool(adapter.calls), value != 0)
                self.assertEqual(text, "" if value == 0 else "전사")
                if value == 0:
                    self.assertEqual(session.skipped[0]["reason"], "exact_zero_pcm")
                    self.assertFalse(session.results)
                with self.assertRaises(ValueError):
                    session._offer("final", 99, 16000, 17600, array("h", [0] * 1600))
            finally:
                session.close()

    def test_browser_and_alsa_receipts_identify_capture_clock(self):
        for browser, source, clock in [(True, "browser", "첫 블록"), (False, "alsa", "arecord")]:
            receipt = microphone_metadata(
                "mic", 30, "문장", browser=browser, native=True, chunk_ms=80
            )
            self.assertEqual(receipt["input"]["source"], source)
            self.assertIn(clock, receipt["input"]["clock_scope"])
            self.assertEqual("ALSA" in receipt["scope"], not browser)
            self.assertEqual("arecord" in receipt["input"]["clock_scope"], not browser)

    def test_warmup_reuses_verified_track_without_gap_or_next_clip(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / "track.jsonl"
            rows = []
            for index in (1, 2):
                wav = root / f"{index}.wav"
                write_wav(wav, [index] * 1600)
                rows.append(
                    {
                        "id": str(index),
                        "audio_path": wav.name,
                        "audio_sha256": digest(wav),
                        "reference": "말",
                    }
                )
            manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
            track, sources, _ = prepare_track(root, manifest, gap_s=1)
            manifest.unlink()
            warmup, record = prepare_warmup(root, manifest, None, {}, track=track, sources=sources)
            self.assertEqual(warmup.samples, track.samples[:1600])
            self.assertEqual(warmup.sha256, rows[0]["audio_sha256"])
            self.assertEqual(record["source_frames"], 1600)
            # 명시한 별도 원음의 무결성 검사는 계속 수행한다.
            manifest.write_text(json.dumps(rows[1]))
            separate, record = prepare_warmup(
                root, manifest, manifest, {}, track=track, sources=sources
            )
            self.assertEqual(record["source_id"], "2")
            self.assertEqual(record["manifest_sha256"], digest(manifest))
            self.assertEqual(separate.samples, track.samples[17600:19200])
            write_wav(root / "2.wav", [3] * 1600)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                prepare_warmup(root, manifest, manifest, {}, track=track, sources=sources)

    def test_long_source_warmup_is_bounded_without_truncating_replay_input(self):
        class Loaded:
            model_files = {}
            metadata = {"backend": "mock"}

            def __init__(self):
                self.calls = []
                self.closed = False

            def load(self):
                pass

            def close(self):
                self.closed = True

            def transcribe(self, audio):
                self.calls.append(audio.samples)
                return "워밍업"

        root = Path(__file__).resolve().parents[2]
        for seconds, maximum in ((1, 5), (60, 5), (60, 3)):
            with self.subTest(seconds=seconds, maximum=maximum):
                with tempfile.TemporaryDirectory() as temporary:
                    directory = Path(temporary)
                    wav = directory / "source.wav"
                    write_wav(wav, array("h", (i % 5000 for i in range(seconds * 16000))))
                    original = load_audio(wav, 16000)
                    manifest = directory / "manifest.jsonl"
                    manifest.write_text(
                        json.dumps(
                            {
                                "id": "source",
                                "reference": "전사",
                                "audio_path": str(wav),
                                "audio_sha256": digest(wav),
                            }
                        )
                    )
                    vad_model = directory / "vad.onnx"
                    vad_model.write_bytes(b"fixture")
                    adapter = Loaded()

                    def inspect_replay(session, audio, *args, **kwargs):
                        self.assertEqual(audio.samples, original.samples)
                        raise RuntimeError("fixture: full replay input inspected")

                    with (
                        patch("edge_asr.replay.limits_verified", return_value=True),
                        patch("edge_asr.replay.run_paced", side_effect=inspect_replay),
                    ):
                        info = run(
                            root,
                            root / "configs/gguf.toml",
                            manifest,
                            directory / "run",
                            vad_model,
                            adapter_factory=lambda *_: adapter,
                            vad_factory=lambda _: BoundedProbabilityVad(Probability()),
                            gap_s=0,
                            max_segment_s=maximum,
                        )
                    expected = original.samples[: maximum * 16000]
                    self.assertEqual(adapter.calls, [expected] * 4)
                    self.assertTrue(adapter.closed)
                    self.assertEqual(
                        info["error"]["message"], "fixture: full replay input inspected"
                    )
                    self.assertTrue(all(r["status"] == "success" for r in info["warmup"]))
                    self.assertEqual(info["warmup_input"]["source_frames"], seconds * 16000)
                    self.assertEqual(info["warmup_input"]["end_frame"], len(expected))
                    self.assertEqual(
                        info["warmup_input"]["payload_float32_sha256"], float_digest(expected)
                    )
                    self.assertEqual(info["audio"]["frames"], seconds * 16000)
                    self.assertEqual(digest(wav), original.sha256)

    def test_runner_preserves_failed_calls_and_refuses_existing_output(self):
        class Loaded(Adapter):
            model_files = {}
            metadata = {"backend": "mock"}
            supports_token_stream = True

            def __init__(self, fail):
                super().__init__()
                self.fail, self.count, self.closed = fail, 0, False

            def load(self):
                pass

            def close(self):
                self.closed = True

            def transcribe(self, audio):
                self.count += 1
                if self.fail and self.count > 4:
                    raise ValueError("fixture replay failure")
                return "전사"

            def transcribe_stream(self, audio, emit):
                emit(
                    {
                        "hypothesis": "전",
                        "token_index": 1,
                        "native_elapsed_s": 0.01,
                        "piece_hex": "전".encode().hex(),
                    }
                )
                return self.transcribe(audio)

        root = Path(__file__).resolve().parents[2]
        for config, fail, tokens, microphone in (
            (config, fail, tokens, microphone)
            for config in ("onnx", "gguf")
            for fail in (False, True)
            for tokens in ((False, True) if config == "gguf" else (False,))
            for microphone in (False, True)
        ):
            with self.subTest(config=config, fail=fail), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary)
                wav = directory / "one.wav"
                write_wav(wav, [1000] * 12800 + [0] * 8000)
                manifest = directory / "manifest.jsonl"
                manifest.write_text(
                    json.dumps(
                        {
                            "id": "one",
                            "reference": "전사",
                            "audio_path": str(wav),
                            "audio_sha256": digest(wav),
                        }
                    )
                )
                vad_model = directory / "vad.onnx"
                vad_model.write_bytes(b"fixture")
                adapter = Loaded(fail)
                output = directory / "run"

                def capture(device, seconds, output, telemetry, accept, **callbacks):
                    audio = load_audio(wav, 16000)
                    (output / "recording.wav").write_bytes(wav.read_bytes())
                    now = time.perf_counter_ns()
                    telemetry["t0_monotonic_ns"] = now
                    callbacks["on_start"](now)
                    for start in range(0, len(audio.samples), 1600):
                        end = min(start + 1600, len(audio.samples))
                        accept(audio.samples[start:end], start, end)
                    telemetry.update(complete=True, dropped_chunks=0)
                    return audio

                reference = "" if microphone and config == "onnx" and not fail else "전사"
                with (
                    patch("edge_asr.replay.limits_verified", return_value=True),
                    patch("edge_asr.microphone.record", side_effect=capture),
                ):
                    info = run(
                        root,
                        root / f"configs/{config}.toml",
                        manifest,
                        output,
                        vad_model,
                        adapter_factory=lambda *_: adapter,
                        vad_factory=lambda _: BoundedProbabilityVad(Probability()),
                        gap_s=0,
                        vad_max_speech_s=30,
                        partial_after_s=0.2,
                        partial_interval_s=0.2,
                        token_stream=tokens,
                        microphone_device="fixture" if microphone else None,
                        reference=reference,
                    )
                    self.assertEqual(info["status"], "failed" if fail else "completed")
                    self.assertEqual(
                        info["config"]["model"]["family"],
                        "qwen3_asr" if config == "onnx" else "qwen3_gguf",
                    )
                    self.assertTrue(info["telemetry"]["complete"])
                    self.assertTrue(adapter.closed)
                    self.assertIsNone(info["engine_ttft_s"])
                    if microphone and not reference:
                        self.assertIsNone(info["final_transcript_score"])
                    else:
                        self.assertEqual(
                            info["final_transcript_score"]["cer"], 1.0 if fail else 0.0
                        )
                    self.assertEqual(info["failed_calls"] > 0, fail)
                    self.assertTrue((output / "jobs.jsonl").exists())
                    self.assertEqual(bool(info["token_timings"]), tokens)
                    if tokens:
                        self.assertLessEqual(
                            info["first_visible_caption_from_track_start_s"],
                            info["first_caption_from_track_start_s"] or float("inf"),
                        )
                    before = digest(output / "worker.json")
                    with self.assertRaises(FileExistsError):
                        run(root, root / f"configs/{config}.toml", manifest, output, vad_model)
                    self.assertEqual(before, digest(output / "worker.json"))

    def test_generating_final_remains_provisional_and_is_cleared_on_failure(self):
        class Streaming(Adapter):
            supports_token_stream = True

            def transcribe_stream(self, audio, emit):
                emit(
                    {
                        "hypothesis": "한",
                        "token_index": 1,
                        "native_elapsed_s": 0.01,
                        "piece_hex": "한".encode().hex(),
                    }
                )
                self.entered.set()
                if not self.release.wait(3):
                    raise TimeoutError("fixture token wait")
                if self.fail:
                    raise ValueError("fixture terminal failure")
                return "한 글"

        for fail in (False, True):
            adapter, events = Streaming(), []
            adapter.fail = fail
            session = CaptionSession(
                adapter,
                BoundedProbabilityVad(Probability()),
                20800,
                events.append,
                {"t0_monotonic_ns": time.perf_counter_ns()},
                partials=False,
                token_stream=True,
            )
            try:
                for start in range(0, 20800, 1600):
                    value = 0.25 if start < 12800 else 0.0
                    session.accept_at(session, array("f", [value] * 1600), start, start + 1600)
                self.assertTrue(adapter.entered.wait(2))
                self.assertEqual(session.position, 20800)
                self.assertEqual(session.text(), "한")
                self.assertEqual(session.text(final_only=True), "")
                adapter.release.set()
                text = session.finish_stream(session)
                self.assertEqual(text, "" if fail else "한 글")
                self.assertIsNone(session.partial)
                self.assertEqual(session.results[0]["status"], "failed" if fail else "success")
                self.assertEqual(
                    [e["status"] for e in events if e["type"] == "token"], ["provisional"]
                )
            finally:
                adapter.release.set()
                session.close()

    def test_failed_audio_preparation_keeps_final_in_fifo(self):
        class UnavailablePreparation(Adapter):
            prepare_final_audio = True

            def offer_final_audio(self, job_id, samples):
                raise RuntimeError("prepare thread unavailable")

        adapter, events = UnavailablePreparation(), []
        worker = DecodeWorker(adapter, events.append)
        self.addCleanup(worker.abort)
        pcm = array("f", [0.1] * 1600)
        worker.submit("partial", 0, 0, 1600, pcm, 1600)
        self.assertTrue(adapter.entered.wait(2))
        worker.submit("final", 0, 0, 1600, pcm, 1600)
        adapter.release.set()
        worker.finish(3)
        (final,) = [e for e in events if e["type"] == "result" and e["kind"] == "final"]
        self.assertEqual(final["status"], "success")
        self.assertFalse(final["audio_prepare_offered"])
        self.assertEqual(final["audio_prepare_error"], "prepare thread unavailable")

    def test_one_inflight_latest_partial_and_finals_first(self):
        adapter, events = Adapter(), []
        worker = DecodeWorker(adapter, events.append, capacity=1)
        self.addCleanup(worker.abort)
        pcm = array("f", [0.1] * 1600)
        worker.submit("partial", 0, 0, 1600, pcm, 1600)
        self.assertTrue(adapter.entered.wait(2))
        worker.submit("partial", 0, 0, 1600, pcm, 1600)
        worker.submit("partial", 0, 0, 1600, pcm, 1600)
        worker.submit("final", 0, 0, 1600, pcm, 1600)
        with self.assertRaisesRegex(RuntimeError, "final_queue_full"):
            worker.submit("final", 1, 1600, 3200, pcm, 3200)
        with self.assertRaises(ValueError):
            worker.submit("partial", 1, 1600, 3200, pcm, 3000)
        adapter.release.set()
        worker.finish(3)
        self.assertEqual([e["kind"] for e in events if e["type"] == "result"], ["partial", "final"])
        self.assertEqual(sum(e["type"] == "coalesced" for e in events), 2)
        self.assertLessEqual(worker.queue_peak, 2)

    def test_decode_failure_is_recorded_and_does_not_erase_final(self):
        class Failing(Adapter):
            def transcribe(self, audio):
                if len(audio.samples) == 320:
                    raise ValueError("fixture short audio")
                return "최종"

        events = []
        worker = DecodeWorker(Failing(), events.append)
        self.addCleanup(worker.abort)
        worker.submit("final", 0, 0, 320, array("f", [0] * 320), 320)
        worker.submit("final", 1, 320, 960, array("f", [0] * 640), 960)
        worker.finish(3)
        results = [e for e in events if e["type"] == "result"]
        self.assertEqual([r["status"] for r in results], ["failed", "success"])
        self.assertEqual(results[0]["error"]["type"], "ValueError")

    def test_input_continues_while_decode_is_blocked_and_gap_is_rejected(self):
        adapter, events = Adapter(), []
        telemetry = {"t0_monotonic_ns": time.perf_counter_ns()}
        session = CaptionSession(
            adapter,
            BoundedProbabilityVad(Probability()),
            16000,
            events.append,
            telemetry,
            partial_after_s=0.2,
            partial_interval_s=0.1,
        )
        self.addCleanup(session.close)
        for start in range(0, 8000, 1600):
            session.accept_at(session, array("f", [0.25] * 1600), start, start + 1600)
        self.assertTrue(adapter.entered.wait(2))
        self.assertEqual(session.position, 8000)
        self.assertTrue(all(e["end_frame"] <= e["available_frame"] for e in events))
        self.assertTrue(all(len(pcm) <= 8000 for pcm in adapter.calls))
        with self.assertRaisesRegex(RuntimeError, "capture_gap"):
            session.accept_at(session, array("f", [0] * 1600), 9600, 11200)
        adapter.release.set()

    def test_real_paced_producer_and_partial_before_audio_end(self):
        from edge_asr.dataset import Audio

        adapter, events, telemetry = Adapter(), [], {}
        adapter.release.set()
        pcm = array("f", [0.25] * 12800 + [0] * 8000)
        session = CaptionSession(
            adapter,
            BoundedProbabilityVad(Probability()),
            len(pcm),
            events.append,
            telemetry,
            partial_after_s=0.2,
            partial_interval_s=0.2,
        )
        self.addCleanup(session.close)
        with tempfile.TemporaryDirectory() as temporary:
            text = run_paced(
                session,
                Audio(pcm, 16000, "fixture"),
                {"chunk_ms": 100, "queue_capacity_chunks": 10, "drain_timeout_s": 5},
                Path(temporary) / "stream",
                telemetry,
                chunk_handler=session.accept_at,
            )
        self.assertEqual(text, "전사")
        self.assertTrue(telemetry["complete"])
        self.assertEqual(telemetry["dropped_chunks"], 0)
        partials = [e for e in events if e["type"] == "result" and e["kind"] == "partial"]
        self.assertTrue(partials)
        self.assertLess(partials[0]["published_s"], 0.8)
        self.assertEqual(session.results[-1]["kind"], "final")

    def test_track_gaps_preserve_old_default_coordinates_and_hashes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_wav(root / "one.wav", [1000] * 1600)
            manifest = root / "manifest.jsonl"
            manifest.write_text(
                "\n".join(
                    json.dumps(
                        {
                            "id": str(i),
                            "reference": "전사",
                            "audio_path": "one.wav",
                            "audio_sha256": digest(root / "one.wav"),
                        }
                    )
                    for i in range(2)
                )
            )
            original, sources, manifest_sha = prepare_track(root, manifest)
            gapped, separated, same_sha = prepare_track(root, manifest, gap_s=1)
            self.assertEqual((len(original.samples), sources[1]["start"]), (3200, 1600))
            self.assertEqual((len(gapped.samples), separated[1]["start"]), (35200, 17600))
            self.assertEqual(original.samples[:1600], gapped.samples[:1600])
            self.assertFalse(any(gapped.samples[1600:17600]))
            self.assertEqual(manifest_sha, same_sha)
            with self.assertRaises(ValueError):
                prepare_track(root, manifest, gap_s=float("nan"))


if __name__ == "__main__":
    unittest.main()
