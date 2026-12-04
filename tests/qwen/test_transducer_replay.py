import tempfile
import time
import unittest
from pathlib import Path

from edge_asr.adapters.transducer_session import TransducerSession
from edge_asr.artifacts import iter_jsonl, write_jsonl
from edge_asr.replay import collect_completed_metrics, session_snapshot


class TransducerReplayTests(unittest.TestCase):
    def test_endpoint_and_eof_commit_without_resetting_on_text_changes(self):
        class Adapter:
            def start_stream(self):
                self.stream = object()
                self.chunks = iter((("안녕", False), ("안녕", True), ("또", False)))
                self.resets = 0
                return self.stream

            def accept_chunk(self, stream, samples, decode):
                self_test.assertIs(stream, self.stream)
                decode(lambda state: self_test.assertIs(state, self.stream), stream)
                text, self.endpoint = next(self.chunks)
                return text

            def is_endpoint(self, stream):
                return self.endpoint

            def reset_endpoint(self, stream):
                self_test.assertIs(stream, self.stream)
                self.resets += 1

            def finish_stream(self, stream, decode):
                self_test.assertIs(stream, self.stream)
                return "또 봐"

        self_test = self
        adapter = Adapter()
        events = []
        session = TransducerSession(
            adapter,
            events.append,
            {"t0_monotonic_ns": time.perf_counter_ns()},
            frames=3,
            retain_partial_text=False,
        )
        stream = session.start_stream()
        for start in range(3):
            session.accept_at(stream, [0], start, start + 1)
        self.assertEqual(session.finish_stream(stream), "안녕 또 봐")
        self.assertEqual(adapter.resets, 1)
        self.assertEqual(session.scheduler_stats["decode_steps"], 3)
        self.assertEqual([row["kind"] for row in events], ["partial", "final", "partial", "final"])
        self.assertEqual([row["reason"] for row in session.segments], ["native_endpoint", "eof"])
        self.assertEqual(events[-1]["owned_start_frame"], 2)
        self.assertTrue(session.metadata()["complete"])
        self.assertEqual([row["hypothesis"] for row in events], ["안녕", "안녕", "또", "또 봐"])
        self.assertEqual(session_snapshot(session)["results"], [events[1], events[3]])
        compact_metrics, original_metrics = {}, {}
        with tempfile.TemporaryDirectory() as folder:
            jobs = Path(folder) / "jobs.jsonl"
            write_jsonl(jobs, events)
            inputs = [{"reference": "안녕 또 봐"}]
            collect_completed_metrics(
                compact_metrics, session, lambda: iter_jsonl(jobs), inputs, "안녕 또 봐"
            )
            session.results = events
            collect_completed_metrics(original_metrics, session, events, inputs, "안녕 또 봐")
        self.assertEqual(compact_metrics, original_metrics)

    def test_missing_last_input_is_different_from_a_normal_eof(self):
        session = TransducerSession(None, None, {}, frames=1600)
        with self.assertRaisesRegex(RuntimeError, "원음 프레임"):
            session.finish_stream(None)
        self.assertFalse(session.metadata()["complete"])

    def test_no_decode_does_not_republish_or_probe_endpoint(self):
        from types import SimpleNamespace

        texts = iter((None, "원문", None))
        endpoint_calls = []
        adapter = SimpleNamespace(
            accept_decoded_chunk=lambda *args: next(texts),
            is_endpoint=lambda stream: endpoint_calls.append(stream) or False,
            finish_stream=lambda *args: "원문",
        )
        events = []
        session = TransducerSession(
            adapter,
            events.append,
            {"t0_monotonic_ns": time.perf_counter_ns()},
            frames=3,
            result_on_decode=True,
        )
        replies = [session.accept_at(None, [0], index, index + 1) for index in range(3)]
        self.assertEqual(replies, ["", "원문", "원문"])
        self.assertEqual(len(endpoint_calls), 1)
        self.assertEqual(session.scheduler_stats["skipped_result_reads"], 2)
        self.assertEqual(session.finish_stream(None), "원문")
        self.assertEqual([row["end_frame"] for row in events], [2, 3])

    def test_blank_partial_endpoint_and_eof_are_ordered_without_empty_finals(self):
        from types import SimpleNamespace

        replies = iter((("그분이", False), ("", False), ("", True), ("이어", False)))
        endpoint = False

        def accept(*args):
            nonlocal endpoint
            text, endpoint = next(replies)
            return text

        adapter = SimpleNamespace(
            start_stream=object,
            accept_chunk=accept,
            is_endpoint=lambda _: endpoint,
            reset_endpoint=lambda _: None,
            finish_stream=lambda *args: "",
        )
        events = []
        session = TransducerSession(
            adapter, events.append, {"t0_monotonic_ns": time.perf_counter_ns()}, frames=4
        )
        stream = session.start_stream()
        for start in range(4):
            session.accept_at(stream, [0], start, start + 1)
        self.assertEqual(session.finish_stream(stream), "")
        self.assertEqual([e["job_id"] for e in events], list(range(5)))
        self.assertEqual(
            [e["reason"] for e in events if e["type"] == "segment_end"], ["native_endpoint", "eof"]
        )
        self.assertEqual([e["segment_id"] for e in events], [0, 0, 0, 1, 1])
        self.assertEqual(len(session.results), 3)
        self.assertEqual(session.segments, [])
        self.assertTrue(session.complete)
