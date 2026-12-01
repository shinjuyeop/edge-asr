import time
import unittest

from edge_asr.adapters.transducer_session import TransducerSession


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
            adapter, events.append, {"t0_monotonic_ns": time.perf_counter_ns()}, frames=3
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

    def test_missing_last_input_is_different_from_a_normal_eof(self):
        session = TransducerSession(None, None, {}, frames=1600)
        with self.assertRaisesRegex(RuntimeError, "원음 프레임"):
            session.finish_stream(None)
        self.assertFalse(session.metadata()["complete"])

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
