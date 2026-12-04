"""공통 자막 이벤트로 상태 유지형 Transducer의 청크·endpoint를 기록한다."""

import time
from collections import defaultdict

from edge_asr.metrics import distribution


class TransducerSession:
    def __init__(
        self,
        adapter,
        emit,
        telemetry,
        *,
        frames=None,
        trace=None,
        input_gain=None,
        retain_partial_text=True,
        result_on_decode=False,
        trace_stages=False,
    ):
        self.adapter, self.emit, self.telemetry = adapter, emit, telemetry
        self.frames = frames
        self.trace = trace
        self.input_gain = input_gain
        self.retain_partial_text = retain_partial_text
        self.result_on_decode = result_on_decode
        self.stage_times = defaultdict(list) if trace_stages else None
        if self.stage_times is not None:
            adapter.replay_stage_times = self.stage_times
        self.complete = False
        self.results, self.segments, self.skipped = [], [], []
        self.token_timings = {}
        self.position = self.segment_start = self.segment_id = 0
        self.text = ""
        self.chunks = []
        self.decode_windows = defaultdict(list)
        self.empty_endpoints = 0
        self.event_id = 0
        self.skipped_result_reads = 0

    def _snapshot(self, stream, reason):
        if self.trace is not None:
            self.trace(
                {
                    "reason": reason,
                    "segment_id": self.segment_id,
                    "start_frame": self.segment_start,
                    "end_frame": self.position,
                    **self.adapter.token_snapshot(stream),
                }
            )

    def metadata(self):
        return {
            "strategy": "stateful_transducer",
            "segmentation": "sherpa_onnx_endpoint_and_eof",
            "input": "streaming_pcm_gain" if self.input_gain is not None else "original_pcm",
            "complete": self.complete,
            "frame_scope": "엔진에 전달한 원음 범위. 음향 토큰의 끝이나 모델 내부 lookahead 제외 시점이 아님.",
        }

    @property
    def scheduler_stats(self):
        stats = {
            "mode": "native_streaming",
            "decode_steps": len(self.chunks),
            "decode_wall_s": sum(self.chunks),
            "decode_step_s": distribution(self.chunks, include_p99=True),
            "decode_5min_s": {
                window: distribution(values, include_p99=True)
                for window, values in self.decode_windows.items()
            },
            "empty_endpoints": self.empty_endpoints,
            "skipped_result_reads": self.skipped_result_reads,
        }
        if self.stage_times is not None:
            stats["stages"] = {
                stage: dict(distribution(times, include_p99=True), total_s=sum(times))
                for stage, times in self.stage_times.items()
            }
        return stats

    def _decode(self, decode, stream):
        start = time.perf_counter()
        decode(stream)
        elapsed = time.perf_counter() - start
        self.chunks.append(elapsed)
        window_start_s = max(0, self.position - 1) // (300 * 16000) * 300
        self.decode_windows[window_start_s].append(elapsed)

    def _publish(self, kind, text, begin, elapsed, *, empty_end=None):
        identifier = self.event_id
        self.event_id += 1
        row = {
            "type": "result",
            "kind": kind,
            "job_id": identifier,
            "revision": identifier,
            "segment_id": self.segment_id,
            "status": "success",
            "displayed": bool(text.strip()),
            "hypothesis": text,
            "start_frame": self.segment_start,
            "owned_start_frame": self.segment_start,
            "end_frame": self.position,
            "available_frame": self.position,
            "started_monotonic_s": begin,
            "published_s": time.perf_counter() - self.telemetry["t0_monotonic_ns"] / 1e9,
            "queue_wait_s": None,
            "inference_s": elapsed,
        }
        if empty_end is None:
            if kind == "partial" and not self.retain_partial_text:
                self.results.append(
                    {
                        k: row[k]
                        for k in ("status", "displayed", "kind", "published_s", "queue_wait_s")
                    }
                )
            else:
                self.results.append(row)
        else:
            row.update(type="segment_end", reason=empty_end)
        if self.stage_times is None:
            self.emit(row)
        else:
            start = time.perf_counter()
            self.emit(row)
            self.stage_times["event_log_and_caption_enqueue"].append(time.perf_counter() - start)

    def _commit(self, text, begin, elapsed, reason):
        if self.position <= self.segment_start:
            return
        if text.strip():
            self._publish("final", text, begin, elapsed)
            self.segments.append(
                {
                    "segment_id": self.segment_id,
                    "owned_start_frame": self.segment_start,
                    "owned_end_frame": self.position,
                    "reason": reason,
                }
            )
        else:
            self.empty_endpoints += 1
            self._publish("final", "", begin, elapsed, empty_end=reason)
        self.segment_start = self.position
        self.segment_id += 1
        self.text = ""

    def start_stream(self):
        return self.adapter.start_stream()

    def accept_at(self, stream, samples, start, end):
        if start != self.position:
            raise RuntimeError(
                "입력 프레임이 누락되었습니다. Transducer 상태의 시간축이 불연속입니다."
            )
        self.position = end
        begin = time.perf_counter()
        if self.input_gain is not None:
            samples = self.input_gain.process(samples)
        if self.result_on_decode:
            text = self.adapter.accept_decoded_chunk(stream, samples, self._decode)
            if text is None:
                self.skipped_result_reads += 1
                return self.text
        else:
            text = self.adapter.accept_chunk(stream, samples, self._decode)
        elapsed = time.perf_counter() - begin
        if self.adapter.is_endpoint(stream):
            self._snapshot(stream, "native_endpoint")
            self._commit(text, begin, elapsed, "native_endpoint")
            self.adapter.reset_endpoint(stream)
        elif text != self.text:
            self._snapshot(stream, "partial")
            self._publish("partial", text, begin, elapsed)
            self.text = text
        return text

    def finish_stream(self, stream):
        if self.complete:
            raise RuntimeError("이미 종료한 Transducer 세션입니다.")
        if self.frames is not None and self.position != self.frames:
            raise RuntimeError("EOF까지 도착하지 못한 원음 프레임이 있습니다.")
        begin = time.perf_counter()
        text = self.adapter.finish_stream(stream, self._decode)
        self._snapshot(stream, "eof")
        self._commit(text, begin, time.perf_counter() - begin, "eof")
        self.complete = True
        return " ".join(row["hypothesis"] for row in self.results if row["kind"] == "final")
