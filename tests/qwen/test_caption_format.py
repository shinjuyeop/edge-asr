import tempfile
import time
import unittest
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

from edge_asr.artifacts import read_jsonl
from edge_asr.captions.format import MAX_CHARS, CaptionFormatter, format_caption, format_spaces
from edge_asr.captions.incremental import RecentSpacing, SpacingSchedule, skeleton
from edge_asr.captions.sidecar import CaptionSidecar
from edge_asr.metrics import normalize


class CaptionFormatTests(unittest.TestCase):
    def test_partial_sidecar_round_trips_mixed_records_and_rejects_missing_anchor(self):
        encoder, decoder = CaptionSidecar(), CaptionSidecar()
        first = {
            "kind": "partial",
            "segment_id": 3,
            "job_id": 8,
            "published_s": 2.06,
            "hypothesis": "오전 회의에서 Pi 5를 소개합니다. " * 15,
        }
        second = {
            **first,
            "job_id": 9,
            "published_s": 2.62,
            "hypothesis": first["hypothesis"] + "다음",
        }
        final = {**second, "kind": "final", "job_id": 10}
        written = [encoder.encode(row) for row in (first, second, final)]
        self.assertEqual(written[1]["prefix_job_id"], 8)
        self.assertNotIn("hypothesis", written[1])
        self.assertIn("hypothesis", written[2])
        with self.assertRaisesRegex(ValueError, "접두부 참조"):
            decoder.decode(written[1])
        self.assertEqual([decoder.decode(row) for row in written], [first, second, final])

    def test_recent_spacing_keeps_prefix_and_respects_raw_revision(self):
        spacing = RecentSpacing()
        raw = "가나다" * 35
        formatter = lambda text: format_spaces(text, lambda s: s.replace("나다", "나 다"))
        result, outcome, length = spacing.propose(1, raw, formatter)
        self.assertEqual(outcome, "formatted")
        self.assertEqual(length, 104)
        spacing.remember(1, raw, result)
        extended = raw + "가나다" * 30
        display, _, length = spacing.propose(1, extended, formatter)
        self.assertEqual(skeleton(display), extended)
        self.assertEqual(length, 104)
        self.assertIn("나 다", display[:95])
        revised = "라" + extended[1:]
        self.assertEqual(skeleton(spacing.propose(1, revised, formatter)[0]), revised)
        self.assertEqual(spacing.propose(2, extended, formatter)[0][:95], extended[:95])

    def test_schedule_adapts_to_changed_text_and_new_segment(self):
        schedule = SpacingSchedule("adaptive")
        row = {"segment_id": 1, "published_s": 0, "hypothesis": "안녕"}
        self.assertTrue(schedule.due(row))
        self.assertFalse(schedule.due({**row, "published_s": 20}))
        self.assertFalse(schedule.due({**row, "published_s": 0.8, "hypothesis": "안녕하세요"}))
        self.assertTrue(
            schedule.due({**row, "published_s": 0.9, "hypothesis": "안녕하세요오늘날씨예요"})
        )
        self.assertTrue(schedule.due({**row, "segment_id": 2, "published_s": 1}))

    def test_empty_revision_cancels_inflight_partial_and_keeps_final(self):
        from functools import partial

        started, release = Event(), Event()

        def spacer(text):
            if text == "안들려":
                started.set()
                release.wait(1)
            return text.replace("안들", "안 들")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "captions.jsonl"
            telemetry = {"t0_monotonic_ns": time.perf_counter_ns()}
            model = partial(format_caption, spacer=spacer, tokenize=lambda _: [])
            with patch("edge_asr.captions.format.load_formatter", return_value=(model, {})):
                formatter = CaptionFormatter(None, path, telemetry, partial_policy="1.0")
            row = {
                "type": "result",
                "kind": "partial",
                "status": "success",
                "segment_id": 1,
                "revision": 1,
                "job_id": 1,
                "start_frame": 0,
                "end_frame": 16000,
                "hypothesis": "안들려",
                "published_s": 0,
            }
            formatter.submit(row)
            try:
                self.assertTrue(started.wait(1))
                formatter.submit({**row, "revision": 2, "job_id": 2, "hypothesis": ""})
                formatter.submit(
                    {**row, "kind": "final", "revision": 3, "job_id": 3, "hypothesis": "안들려요"}
                )
            finally:
                release.set()
            report = formatter.finish()
            (final,) = read_jsonl(path)
            self.assertEqual(final["kind"], "final")
            self.assertEqual(final["hypothesis"], "안 들려요")
            self.assertEqual(report["partial_spacing"]["counts"]["superseded"], 1)

    def test_spacing_preserves_ascii_value_and_repetition(self):
        raw = "지금3.0GHz와12 34입니다반복반복했습니다"
        suggested = "지금 3. 0GHz와 1234입니다 반복 반복 했습니다"
        token = SimpleNamespace(tag="EF", form="습니다")
        text, kind = format_caption(raw, lambda _: suggested, lambda _: [token])
        self.assertEqual(text, "지금 3.0GHz와 12 34입니다 반복 반복 했습니다.")
        self.assertEqual(normalize(text), normalize(raw))
        self.assertEqual(kind, "formatted")
        self.assertEqual(
            format_caption(raw, lambda _: "다른 문장", lambda _: []), (raw, "content_rejected")
        )

    def test_terminal_marker_requires_known_ending(self):
        token = SimpleNamespace(tag="NNG", form="바다")
        self.assertEqual(format_caption("바다", str, lambda _: [token]), ("바다", "unchanged"))
        question = SimpleNamespace(tag="EF", form="ᆸ니까")
        self.assertEqual(
            format_caption("언제갑니까", str, lambda _: [question]), ("언제갑니까?", "formatted")
        )

    def test_async_final_sidecar_and_raw_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "captions.jsonl"
            telemetry = {"t0_monotonic_ns": time.perf_counter_ns()}
            target = "edge_asr.captions.format.load_formatter"
            with patch(target, return_value=(lambda text: ("안 들어요.", "formatted"), {})):
                formatter = CaptionFormatter(None, path, telemetry)
            row = {
                "job_id": 7,
                "revision": 2,
                "segment_id": 1,
                "start_frame": 16000,
                "end_frame": 32000,
                "type": "result",
                "kind": "final",
                "status": "success",
                "hypothesis": "안들어요",
                "published_s": 0,
            }
            formatter.submit({**row, "kind": "partial"})
            formatter.submit({**row, "hypothesis": "가" * (MAX_CHARS + 1)})
            formatter.submit(row)
            report = formatter.finish()
            (record,) = read_jsonl(path)
            self.assertEqual(report["counts"], {"oversize": 1, "queued": 1, "formatted": 1})
            self.assertEqual(record["hypothesis"], "안 들어요.")
            self.assertEqual(record["revision"], 2)
            self.assertGreater(record["published_s"], row["published_s"])
            self.assertEqual(row["hypothesis"], "안들어요")

    def test_missing_model_falls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            formatter = CaptionFormatter(directory / "absent", directory / "captions.jsonl", {})
            self.assertIn("unavailable", formatter.finish())
            self.assertFalse((directory / "captions.jsonl").exists())
