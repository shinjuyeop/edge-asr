import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path

from edge_asr.artifacts import iter_jsonl, write_json
from edge_asr.browser_microphone import (
    FINISH,
    FRAMES,
    PCM,
    UPLOAD_HEADER,
    BrowserInput,
    relay,
    unpack_upload,
)
from edge_asr.microphone import record


class BrowserMicrophoneTests(unittest.TestCase):
    def test_packet_shape_and_frame_coordinate(self):
        pcm = b"\x01\x00" * FRAMES
        self.assertEqual(unpack_upload(UPLOAD_HEADER.pack(FRAMES, 2.0) + pcm), (FRAMES, 2.0, pcm))
        for header, data in (
            ((1, 2.0), pcm),
            ((FRAMES, float("nan")), pcm),
            ((0, 2.0), b"x"),
            ((0, 2.0), pcm + b"xx"),
        ):
            with self.subTest(header=header, size=len(data)), self.assertRaises(ValueError):
                unpack_upload(UPLOAD_HEADER.pack(*header) + data)

    def test_reordered_and_duplicate_packets_preserve_frames_and_tail(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            path = output / "input.sock"
            telemetry, accepted = {}, []
            now = time.perf_counter()
            first = b"\x01\x00" * FRAMES
            second = b"\x00\x80" * FRAMES
            tail = b"\xff\x7f" * 37
            with BrowserInput(path) as source:

                def send():
                    relay(path, PCM, FRAMES, now + 0.16, now + 0.18, second)
                    relay(path, PCM, 0, now + 0.08, now + 0.19, first)
                    relay(path, PCM, 0, now + 0.08, now + 0.20, first)
                    relay(path, PCM, 2 * FRAMES, now + 0.163, now + 0.21, tail)
                    relay(path, FINISH, 2 * FRAMES + 37, 0, now + 0.22)

                def accept(_, start, end):
                    accepted.append((start, end))

                record(
                    "browser",
                    5,
                    output,
                    telemetry,
                    accept,
                    start_gate=send,
                    chunk_ms=80,
                    browser=source,
                    browser_timing=lambda: {"clock_offset_s": 0},
                )
            self.assertFalse(path.exists())
            self.assertEqual(
                accepted, [(0, FRAMES), (FRAMES, 2 * FRAMES), (2 * FRAMES, 2 * FRAMES + 37)]
            )
            self.assertEqual(telemetry["browser_duplicate_chunks"], 1)
            self.assertEqual(telemetry["browser_reorder_peak_chunks"], 1)
            self.assertEqual(telemetry["browser_reordered_chunks"], 1)
            self.assertEqual(telemetry["dropped_chunks"], 0)
            self.assertTrue(telemetry["producer_complete"])
            with wave.open(str(output / "recording.wav"), "rb") as wav:
                self.assertEqual(wav.readframes(wav.getnframes()), first + second + tail)
            rows = list(iter_jsonl(output / "stream/producer.jsonl"))
            self.assertIsNone(rows[0]["arrival_jitter_s"])
            self.assertLess(rows[1]["arrival_jitter_s"], 0)

    def test_missing_frame_causes_failure_at_finish(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "input.sock"
            stats = {"dropped_chunks": 0}
            with BrowserInput(path) as source:
                relay(path, PCM, FRAMES, 2, 3, bytes(2 * FRAMES))
                relay(path, FINISH, 2 * FRAMES, 0, 4)
                with self.assertRaisesRegex(ValueError, "종료 프레임"):
                    list(source.chunks(3 * FRAMES, threading.Event(), stats, {}))
            self.assertEqual(stats["dropped_chunks"], 1)

    def test_explicit_cancel_does_not_wait_for_pcm_or_report_a_normal_finish(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "input.sock"
            stop = Path(temp) / "viewer-finish.json"
            with BrowserInput(path) as source:
                write_json(stop, {"error": "브라우저 입력 중단"})
                with self.assertRaisesRegex(RuntimeError, "브라우저 입력 중단"):
                    list(source.chunks(3 * FRAMES, threading.Event(), {}, {}, stop))
