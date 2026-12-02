"""Zipformer 상태·native 호출·표시 기록을 동일 PCM에서 분리하는 고속 진단."""

import argparse
import os
import resource
import subprocess
import time
from collections import defaultdict
from pathlib import Path

from edge_asr.adapters import create_adapter
from edge_asr.adapters.transducer_session import TransducerSession
from edge_asr.artifacts import digest, write_event, write_json
from edge_asr.config import load_evaluation_config
from edge_asr.dataset import Audio, float_digest, prepare_track
from edge_asr.qwen.profiling import NativeTrace
from edge_asr.replay import ZIPFORMER_INPUT_CHUNK_MS
from edge_asr.resources import measure_process, process_sample
from edge_asr.runtime import runtime_info
from edge_asr.streaming import run_unpaced

ROLES = {2: "encoder", 3: "predictor", 4: "joiner"}


class TimedRecognizer:
    def __init__(self, recognizer, session):
        self.recognizer = recognizer
        self.session = session

    def __getattr__(self, name):
        return getattr(self.recognizer, name)

    def get_result(self, stream):
        start = time.perf_counter_ns()
        try:
            return self.recognizer.get_result(stream)
        finally:
            self.session.step["read_text_ns"] += time.perf_counter_ns() - start


class ProfileSession(TransducerSession):
    def __init__(self, adapter, emit, telemetry, *, frames, hook, keep_history, steps):
        super().__init__(adapter, emit, telemetry, frames=frames)
        self.hook, self.keep_history, self.steps = hook, keep_history, steps
        self.step = defaultdict(int)

    def _decode(self, decode, stream):
        if self.hook:
            self.hook.begin(True)
        began = time.perf_counter_ns()
        decode(stream)
        end = time.perf_counter_ns()
        self.step["decode_ns"] += end - began
        self.step["decode_calls"] += 1
        if self.hook:
            previous = began
            events = self.hook.end()
            if not events or events[0]["kind"] != 2:
                raise RuntimeError("native decode의 첫 ORT 호출이 Encoder가 아닙니다.")
            for event in events:
                role = ROLES.get(event["kind"])
                a, b = event["begin_ns"], event["end_ns"]
                if role is None or event["failed"] or not previous <= a <= b <= end:
                    raise RuntimeError("ORT 단계·시간 경계를 확인할 수 없습니다.")
                previous = b
                self.step[role + "_ns"] += b - a
                self.step[role + "_calls"] += 1
            self.step["before_encoder_ns"] += events[0]["begin_ns"] - began
            self.step["after_last_ort_ns"] += end - previous

    def _publish(self, kind, text, begin, elapsed, *, empty_end=None):
        start = time.perf_counter_ns()
        super()._publish(kind, text, begin, elapsed, empty_end=empty_end)
        if not self.keep_history and kind == "partial":
            self.results.pop()
        self.step["publish_ns"] += time.perf_counter_ns() - start
        self.step["text_chars"] = len(text)

    def accept_at(self, stream, samples, start, end):
        began = time.perf_counter_ns()
        previous_chars = len(self.text)
        self.step.clear()
        text = super().accept_at(stream, samples, start, end)
        self.record(began, previous_chars, "input")
        return text

    def finish_stream(self, stream):
        began = time.perf_counter_ns()
        previous_chars = len(self.text)
        self.step.clear()
        text = super().finish_stream(stream)
        self.record(began, previous_chars, "eof")
        return text

    def record(self, began, previous_chars, phase):
        elapsed = time.perf_counter_ns() - began
        write_event(
            self.steps,
            {
                "pcm_end": self.position,
                "phase": phase,
                "python_and_native_ns": elapsed,
                "prior_chars": previous_chars,
                "resident_results": len(self.results),
                "event_count": self.event_id,
                **self.step,
            },
        )


def profile(args):
    root = Path.cwd()
    config = load_evaluation_config(args.config)
    if config["model"]["family"] != "zipformer":
        raise ValueError("Zipformer 프로필만 지원합니다.")
    audio, _, manifest_sha = prepare_track(root, args.manifest, gap_s=args.gap_s)
    warmup = None
    if args.warmup_s:
        samples = audio.samples[: round(args.warmup_s * audio.sample_rate_hz)]
        warmup = Audio(samples, audio.sample_rate_hz, float_digest(samples))
    if args.seconds is not None:
        del audio.samples[round(args.seconds * audio.sample_rate_hz) :]
    hook = NativeTrace(args.ort_hook) if args.ort_hook else None
    adapter = create_adapter(config["model"], audio.sample_rate_hz, root)
    args.output.mkdir(parents=True, exist_ok=True)
    receipt = {
        "process_id": os.getpid(),
        "address_space_limit_bytes": resource.getrlimit(resource.RLIMIT_AS),
    }
    write_json(args.output / "profile.json", {**receipt, "status": "preparing"})
    telemetry, resources = {}, {}
    try:
        adapter.load()
        if hook and hook.library.EdgeTraceSessionMask() != 28:
            raise RuntimeError("Encoder·Predictor·Joiner ORT 세션 마스크가 다릅니다.")
        runtime = runtime_info()
        adapter_model = {name: digest(path) for name, path in adapter.model_files.items()}
        if warmup is not None:
            adapter.transcribe(warmup)
        with (args.output / "steps.jsonl").open("x") as steps:
            events = (args.output / "jobs.jsonl").open("x") if args.retain_events else None

            def emit(row):
                if events:
                    write_event(events, row)

            session = ProfileSession(
                adapter,
                emit,
                telemetry,
                frames=len(audio.samples),
                hook=hook,
                keep_history=args.retain_events,
                steps=steps,
            )
            original = adapter.recognizer
            adapter.recognizer = TimedRecognizer(original, session)
            original_feed = adapter.feed

            def feed(stream, samples):
                start = time.perf_counter_ns()
                try:
                    original_feed(stream, samples)
                finally:
                    session.step["feed_ns"] += time.perf_counter_ns() - start

            adapter.feed = feed
            before = process_sample(os.getpid())
            try:
                with measure_process(resources, sample_device=True):
                    hypothesis = run_unpaced(session, audio, args.input_chunk_ms, telemetry)
                after = process_sample(os.getpid())
            finally:
                adapter.recognizer = original
                if events:
                    events.close()
        write_json(
            args.output / "profile.json",
            {
                **receipt,
                "status": "completed",
                "source_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
                "config_sha256": digest(args.config),
                "manifest_sha256": manifest_sha,
                "model_sha256": adapter_model,
                "pcm_sha256": float_digest(audio.samples),
                "frames": len(audio.samples),
                "input_chunk_ms": args.input_chunk_ms,
                "warmup_frames": len(warmup.samples) if warmup is not None else 0,
                "warmup_pcm_sha256": warmup.sha256 if warmup is not None else None,
                "grouped_ort_calls": bool(hook),
                "op_profile": bool(os.environ.get("EDGE_ASR_ORT_NODE_PROFILE_PREFIX")),
                "retained_events": args.retain_events,
                "ort_trace_sha256": digest(args.ort_hook) if hook else None,
                "runtime": runtime,
                "telemetry": telemetry,
                "segments": session.segments,
                "empty_endpoints": session.empty_endpoints,
                "hypothesis": hypothesis,
                "before": before,
                "after": after,
                "resources": resources,
            },
        )
    finally:
        adapter.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "manifest", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--warmup-s", type=float, default=0)
    parser.add_argument("--gap-s", type=float, default=0)
    parser.add_argument("--input-chunk-ms", type=int, choices=ZIPFORMER_INPUT_CHUNK_MS, default=100)
    parser.add_argument("--retain-events", action="store_true")
    parser.add_argument("--ort-hook", type=Path)
    args = parser.parse_args()
    if args.seconds is not None and not args.seconds >= 0.1:
        parser.error("--seconds는 0.1초 이상이 필요합니다.")
    if not 0 <= args.warmup_s <= 30:
        parser.error("--warmup-s는 0~30초 범위입니다.")
    profile(args)
