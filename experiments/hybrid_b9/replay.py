"""Measure the upstream Hybrid WAV pipeline with Edge PCM, scoring and log formats."""

import argparse
import contextlib
import io
import json
import multiprocessing as mp
import os
import re
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
from asr import workers
from asr.pipeline import StreamingSubtitlePipeline
from config.settings import build_config

from edge_asr.artifacts import digest, read_jsonl, write_event, write_json
from edge_asr.dataset import float_digest, load_audio, prepare_track, write_wav
from edge_asr.metrics import character_errors, distribution
from edge_asr.resources import ProcessSampler
from edge_asr.runtime import environment

RATE = 16000
REPO = Path(__file__).resolve().parents[2]
UPSTREAM_COMMIT = "e4f9eaa3c4573c52b87ddccea61baf4f1bec6985"
WARMUP_PASSES = 2  # The deployed Edge profile calls first_inference and then warmup.
TAG = re.compile(r"^\[(LIVE|REFINE)(?:-FINAL)?\].*? \| (.*)$")


def child(role, config, tasks, events, warmup, ready, output):
    """Warm each upstream recognizer with the same PCM, then run its original worker."""
    stage, times = None, []
    wall0 = time.perf_counter()
    try:
        if role == "live":
            stage = workers.TransducerStage(config)
            for _ in range(WARMUP_PASSES if warmup.size else 0):
                stage.feed(warmup, len(warmup) / RATE)
                stage.finalize(len(warmup) / RATE)
                stage.stream = stage.recognizer.create_stream()
                stage.prev_text, stage.prev_tokens = "", []
            recognizer = stage.recognizer

            class CountedRecognizer:
                def __getattr__(self, name):
                    return getattr(recognizer, name)

                def decode_stream(self, stream):
                    begin = time.perf_counter()
                    recognizer.decode_stream(stream)
                    times.append(time.perf_counter() - begin)

            stage.recognizer = CountedRecognizer()
            workers.TransducerStage = lambda _: stage
            run = workers.run_transducer_worker
        else:
            stage = workers.SenseVoiceRefineStage(config)
            for _ in range(WARMUP_PASSES if warmup.size else 0):
                stage._decode_chunk(warmup)
            decode = stage._decode_chunk

            def counted(samples):
                begin = time.perf_counter()
                result = decode(samples)
                times.append(time.perf_counter() - begin)
                return result

            stage._decode_chunk = counted
            workers.SenseVoiceRefineStage = lambda _: stage
            run = workers.run_refine_worker
        started = time.perf_counter()
        ready.set()
        start_cpu = time.process_time()
        run(config, tasks, events)
        write_json(
            output / f"{role}.json",
            {
                "decode_s": distribution(times, include_p99=True),
                "decode_total_s": sum(times),
                "decode_s_values": times,
                "cpu_s": time.process_time() - start_cpu,
                "initialization_plus_warmup_s": started - wall0,
            },
        )
    finally:
        if stage is None:
            ready.set()


class MeasuredPipeline(StreamingSubtitlePipeline):
    def __init__(self, cfg, output, warmup, mode, log):
        super().__init__(cfg)
        self.output, self.warmup, self.mode, self.log = output, warmup, mode, log
        self.events, self.raw_live, self.display = 0, "", ""
        self.origin = self.audio_end = None
        self.frames = self.chunks = self.max_feed_lag = 0
        self.sampler = ProcessSampler(self.roles, output)

    def roles(self):
        return {
            "parent": os.getpid(),
            "live": self.transducer_proc.pid if self.transducer_proc else None,
            "refine": self.refine_proc.pid if self.refine_proc else None,
        }

    def _start_workers(self):
        ctx = mp.get_context("spawn")
        readiness = []
        for name, role, config, depth in (
            ("transducer", "live", self.cfg.transducer, 32),
            ("refine", "refine", self.cfg.refine, 1),
        ):
            if role == "refine" and self.mode == "live":
                self.refine_done = True
                continue
            tasks, events, ready = ctx.Queue(maxsize=depth), ctx.Queue(), ctx.Event()
            proc = ctx.Process(
                target=child, args=(role, config, tasks, events, self.warmup, ready, self.output)
            )
            for tag, obj in (("task_q", tasks), ("event_q", events), ("proc", proc)):
                setattr(self, f"{name}_{tag}", obj)
            proc.start()
            readiness.append((ready, proc))
        for signal, proc in readiness:
            end = time.monotonic() + 100
            while not signal.wait(0.05):
                if proc.exitcode is not None or time.monotonic() > end:
                    self._stop_workers()
                    raise RuntimeError("Hybrid 워커 로드·워밍업 실패")
            if proc.exitcode is not None:
                self._stop_workers()
                raise RuntimeError("Hybrid 워커 초기화 실패")
        self.sampler.__enter__()
        self.cpu_start = time.process_time()
        self.origin = time.perf_counter()

    def _stop_workers(self):
        try:
            super()._stop_workers()
        finally:
            if self.origin is not None:
                self.elapsed = time.perf_counter() - self.origin
                self.parent_cpu = time.process_time() - self.cpu_start
                self.sampler.__exit__()

    def feed_position(self, frame):
        self.chunks += 1
        self.frames += frame.samples.size
        self.audio_end = frame.end_sec
        if self.cfg.realtime:
            self.max_feed_lag = max(
                self.max_feed_lag, time.perf_counter() - self.origin - frame.end_sec
            )

    def emit(self, kind, text, end, span=None, phase="live"):
        write_event(
            self.log,
            {
                "type": "result",
                "kind": kind,
                "status": "success",
                "segment_id": 0,
                "job_id": self.events,
                "revision": self.events,
                "start_frame": 0,
                "end_frame": min(len(self.source.audio), round(RATE * end)),
                "published_s": time.perf_counter() - self.origin,
                "displayed": bool(text),
                "hypothesis": text,
                "display_phase": phase,
                "refine_audio_span_s": span,
            },
        )
        self.events += 1

    def apply(self, emit, update, phase):
        with contextlib.redirect_stdout(io.StringIO()) as trace:
            emit(update)
        for line in trace.getvalue().splitlines():
            match = TAG.fullmatch(line)
            if match:
                self.display = match[2]
                self.emit(
                    "partial",
                    self.display,
                    self.audio_end or 0,
                    [update.start_sec, update.end_sec] if phase == "refine" else None,
                    phase,
                )
        if phase == "live":
            self.raw_live = update.text

    def _emit_live(self, update):
        self.apply(super()._emit_live, update, "live")

    def _emit_refine(self, update):
        self.apply(super()._emit_refine, update, "refine")


def describe_file(path):
    return {"path": str(path.resolve()), "sha256": digest(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup-manifest", type=Path, required=True)
    parser.add_argument("--gap-s", type=float, default=2)
    parser.add_argument("--mode", choices=("live", "full"), required=True)
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "worker.json").exists():
        raise FileExistsError(output)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM_COMMIT:
        raise RuntimeError(f"Hybrid 체크아웃이 고정 커밋과 다릅니다. {revision}")
    track, sources, manifest_sha = prepare_track(REPO, args.manifest, gap_s=args.gap_s)
    warmup_manifest = read_jsonl(args.warmup_manifest)
    warmup_row = warmup_manifest[0]
    warmup = load_audio(REPO / warmup_row["audio_path"], RATE)
    if warmup.sha256 != warmup_row["audio_sha256"]:
        raise ValueError("Hybrid 워밍업 SHA-256 불일치")
    warmup_pcm = np.asarray(warmup.samples[: int(2.5 * RATE)], dtype=np.float32)
    wav = output / "input.wav"
    write_wav(wav, (round(value * 32768) for value in track.samples))
    cfg = build_config(
        argparse.Namespace(
            config=None,
            audio=wav,
            no_realtime=args.fast,
            max_seconds=None,
            mic=False,
            refine_mode=None,
        )
    )
    files = {
        k: describe_file(getattr(cfg.transducer, k))
        for k in ("tokens", "encoder", "decoder", "joiner")
    }
    if args.mode == "full":
        for name in ("tokens.txt", "model.int8.onnx"):
            files[f"refine/{name}"] = describe_file(cfg.refine.model_dir / name)
    worker = {
        "schema_version": 1,
        "kind": "hybrid_paced_replay",
        "status": "preparing",
        "process_id": os.getpid(),
        "input_pacing": "unpaced" if args.fast else "realtime",
        "source_commit": subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
        ).strip(),
        "upstream_commit": revision,
        "driver_sha256": digest(Path(__file__)),
        "config": {
            "model": {"family": f"hybrid-{args.mode}", "num_threads": cfg.transducer.num_threads}
        },
        "config_file": describe_file(Path("config/default.yaml")),
        "model_files": files,
        "settings": {
            "gap_s": args.gap_s,
            "frame_s": cfg.frame_sec,
            "refine_chunk_s": cfg.refine.chunk_sec,
            "refine_trim_s": cfg.refine.trim_sec,
            "refine_context": cfg.refine.context_mode,
        },
        "input_manifest_sha256": manifest_sha,
        "audio": track.metadata(),
        "sources": sources,
        "warmup_input": {
            "pcm_sha256": float_digest(warmup_pcm),
            "duration_s": len(warmup_pcm) / RATE,
            "passes": WARMUP_PASSES,
        },
        "environment": environment(),
    }
    write_json(output / "worker.json", worker)
    with (output / "jobs.jsonl").open("x", encoding="utf-8") as log:
        engine = MeasuredPipeline(cfg, output, warmup_pcm, args.mode, log)
        if float_digest(engine.source.audio) != track.sha256:
            raise ValueError("공통 입력과 Hybrid WAV PCM 해시가 다릅니다.")
        original_frames = engine.source.iter_frames

        def frames():
            for frame in original_frames():
                engine.feed_position(frame)
                yield frame

        engine.source.iter_frames = frames
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        try:
            engine.run()
        except Exception as error:
            worker.update(
                status="failed", error={"type": type(error).__name__, "message": str(error)}
            )
            write_json(output / "worker.json", worker)
            raise
        if not (
            engine.transducer_done and engine.refine_done and engine.frames == len(track.samples)
        ):
            raise RuntimeError("Hybrid 입력 또는 최종 배출 유실")
        # Terminal snapshot records the display already produced by upstream, plus raw LIVE.
        engine.emit("final", engine.display, track.duration_s, phase="terminal")
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    child_cpu = ru.ru_utime + ru.ru_stime - before.ru_utime - before.ru_stime
    stages = {
        role: json.loads((output / f"{role}.json").read_text())
        for role in (("live", "refine") if args.mode == "full" else ("live",))
    }
    steady = engine.parent_cpu + sum(s["cpu_s"] for s in stages.values())
    rss = [
        sum(item["sample"]["rss_mib"] for item in row["roles"].values() if item["sample"])
        for row in engine.sampler.samples
    ]
    ref = " ".join(row["reference"] for row in sources)
    worker.update(
        status="completed",
        hypothesis=engine.display,
        live_hypothesis=engine.raw_live,
        final_transcript_score=character_errors(ref, engine.display),
        live_transcript_score=character_errors(ref, engine.raw_live),
        telemetry={
            "complete": True,
            "planned_chunks": (len(track.samples) + 159) // 160,
            "processed_chunks": engine.chunks,
            "processed_samples": engine.frames,
            "dropped_chunks": 0,
            "t0_monotonic_ns": round(engine.origin * 1e9),
            "replay_elapsed_s": engine.elapsed,
            "max_source_pacing_slip_s": engine.max_feed_lag,
        },
        pipeline={"complete": True},
        partial_scheduler={"decode_step_s": stages["live"]["decode_s"]},
        hybrid_stages={
            key: {k: v for k, v in info.items() if k != "decode_s_values"}
            for key, info in stages.items()
        },
        replay_resources={
            "elapsed_s": engine.elapsed,
            "process_cpu_s": steady,
            "cpu_4core_pct": steady / engine.elapsed * 25,
            "child_cpu_s_including_load_warmup": child_cpu,
            "resources": {
                "rss_observed_max_mib": max(rss, default=None),
                "scope": "RSS sum of parent, LIVE and REFINE, shared pages may be counted more than once",
            },
        },
        caption_scope="whole-track snapshots; final is the last upstream displayed text at drain",
        failed_calls=0,
        final_count=1,
    )
    write_json(output / "worker.json", worker)


if __name__ == "__main__":
    main()
