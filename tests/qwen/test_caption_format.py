import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from edge_asr.artifacts import read_jsonl
from edge_asr.metrics import normalize
from edge_asr.qwen.realtime.caption_format import MAX_CHARS, CaptionFormatter, format_caption


class CaptionFormatTests(unittest.TestCase):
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
            target = "edge_asr.qwen.realtime.caption_format.load_formatter"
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
