"""WAV와 마이크를 연속 입력해 Transducer 증분 전사 또는 VAD 기반 구간 전사를 실행한다."""

import math
import os
import re
import time
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from threading import Lock

from edge_asr.adapters import ONLINE_TRANSDUCERS, create_adapter
from edge_asr.adapters.input_gain import POLICIES as INPUT_GAIN_POLICIES
from edge_asr.adapters.input_gain import InputGain
from edge_asr.adapters.transducer_session import TransducerSession
from edge_asr.artifacts import digest, iter_jsonl, read_json, write_event, write_json
from edge_asr.browser_microphone import check_browser_stop
from edge_asr.captions.stability import content_updates
from edge_asr.captions.stability import summarize as summarize_stability
from edge_asr.config import load_evaluation_config
from edge_asr.dataset import Audio, float_digest, load_audio, load_manifest, prepare_track
from edge_asr.metrics import character_errors, distribution
from edge_asr.qwen.realtime.session import CaptionSession
from edge_asr.replay_options import ZIPFORMER_INPUT_CHUNK_MS, argument_parser
from edge_asr.resources import measure_process
from edge_asr.runtime import capture_native_stderr, environment, limits_verified, source_revision
from edge_asr.streaming import read_events, run_paced, run_unpaced
from edge_asr.vad_probability import BoundedProbabilityVad, K2SileroProbability

REPLAY_KINDS = {
    "zipformer": "transducer_paced_replay",
    "nemotron": "transducer_paced_replay",
    "sensevoice": "offline_window_paced_replay",
    "whisper": "offline_window_paced_replay",
}
QWEN_REPLAY_KIND = "qwen3_paced_partial_replay"


def session_snapshot(session):
    """현재 세션 상태만 읽는다. 정상 배출 직후와 close 뒤의 호출 시점은 실행기가 정한다."""
    compact = isinstance(session, TransducerSession) and not session.retain_partial_text
    return {
        "results": [row for row in session.results if row["kind"] == "final"]
        if compact
        else session.results,
        **({"results_scope": "finals_only; jobs.jsonl preserves all events"} if compact else {}),
        "segments": session.segments,
        "pipeline": session.metadata()
        if isinstance(session, TransducerSession)
        else session.pipeline.metadata(),
        "partial_scheduler": session.scheduler_stats,
    }


def collect_completed_metrics(info, session, events, sources, hypothesis, *, token_stream=False):
    """정상 배출 직후 전체 시도를 단계별로 기록한다. 집계 도중 실패해도 앞선 지표를 보존한다."""
    successes = [r for r in session.results if r["status"] == "success" and r["displayed"]]
    partials = [r for r in successes if r["kind"] == "partial"]
    finals = [r for r in session.results if r["kind"] == "final"]
    event_rows = events if callable(events) else lambda: events
    submitted = coalesced = 0

    def count_requests():
        nonlocal submitted, coalesced
        for event in event_rows():
            submitted += event["type"] == "submitted"
            coalesced += event["type"] == "coalesced"
            yield event

    info.update(
        caption_stability=summarize_stability(count_requests()),
        content_updates=content_updates(event_rows(), session.segments),
        submitted_requests=submitted,
        coalesced_partial_requests=coalesced,
        first_caption_from_track_start_s=min((r["published_s"] for r in successes), default=None),
        first_partial_from_track_start_s=min((r["published_s"] for r in partials), default=None),
        final_from_owned_end_s=distribution(
            [r["published_s"] - r["end_frame"] / 16000 for r in finals]
        ),
        inference_queue_wait_s=distribution(
            [r["queue_wait_s"] for r in session.results if r["queue_wait_s"] is not None]
        ),
        failed_calls=sum(r["status"] == "failed" for r in session.results),
        cancelled_calls=sum(r["status"] == "cancelled" for r in session.results),
        empty_partial_calls=sum(r.get("failure_kind") == "empty_partial" for r in session.results),
        final_count=len(finals),
        partial_count=len(partials),
        skipped_silence=session.skipped,
    )
    native_ttft = []
    for result in session.results:
        native = (result.get("adapter_result") or {}).get("native_result") or {}
        if native.get("first_generated_token_s") is not None:
            native_ttft.append(native["first_generated_token_s"])
    token_timings = list(session.token_timings.values())
    first_visible = [
        r["first_visible_published_s"]
        for r in token_timings
        if r["first_visible_published_s"] is not None
    ]
    info.update(
        engine_ttft_s=distribution(native_ttft) if native_ttft else None,
        engine_ttft_scope="native 호출 시작→첫 비EOG 생성 토큰. 음성 처리/prefill 포함, 큐·Python 표시는 제외. 전체 시도 범위.",
        first_visible_caption_from_track_start_s=min(
            [r["published_s"] for r in successes] + first_visible, default=None
        ),
        token_timings=token_timings,
        token_display_policy="hold_replayed_prefix_v1" if token_stream else "completed_result",
        token_output_scope="토큰은 UTF-8 접두 문자열의 임시 표시. 이후 실패도 원시/종료 result에 보존하며 임시 가설은 최종 CER에 더하지 않음.",
    )
    reference = " ".join(s["reference"] for s in sources)
    info["final_transcript_score"] = (
        character_errors(reference, hypothesis)
        if all(s["reference"].strip() for s in sources)
        else None
    )
    info["status"] = (
        "completed"
        if not info["failed_calls"]
        and len(finals) + sum(r["kind"] == "final" for r in session.skipped)
        == len(session.segments)
        else "failed"
    )


def prepare_warmup(root, manifest, warmup_manifest, settings, *, track, sources):
    """기본 WAV 입력은 검증한 첫 원음의 범위만 사용한다. 뒤 무음과 다음 원음을 제외한다."""
    if track is not None and warmup_manifest is None:
        source = sources[0]
        source_id = source["id"]
        source_sha = wav_sha = source["audio_sha256"]
        source_frames = source["end"] - source["start"]
        start = source["start"]
    else:
        samples, warmup_manifest_sha256 = load_manifest(warmup_manifest or manifest, root)
        sample = samples[0]
        source_id, source_sha = sample.id, sample.audio_sha256
        track = load_audio(sample.audio_path, 16000)
        wav_sha = track.sha256
        if warmup_manifest is not None and wav_sha != source_sha:
            raise ValueError("별도 워밍업 원음의 SHA-256이 다릅니다.")
        source_frames = len(track.samples)
        start = 0
    maximum = settings.get("max_segment_s", 5)
    if not math.isfinite(maximum) or maximum <= 0:
        raise ValueError("워밍업의 ASR 최대 구간은 유한한 양수여야 합니다.")
    warmup_maximum = settings.get("warmup_max_s", maximum)
    if not math.isfinite(warmup_maximum) or not 0.1 <= warmup_maximum <= maximum:
        raise ValueError("워밍업 상한은 0.1초 이상, ASR 구간 상한 이하여야 합니다.")
    end = min(source_frames, round(warmup_maximum * 16000))
    pcm = track.samples[start : start + end]
    pcm_sha = float_digest(pcm)
    # 전체 원음은 WAV 해시, 잘라낸 구간은 float32 PCM 해시를 기록한다.
    warmup = Audio(pcm, 16000, pcm_sha if end < source_frames else wav_sha)
    metadata = {
        "policy": "leading_warmup_limit_v1"
        if warmup_maximum != maximum
        else "leading_max_segment_v1",
        "source_id": source_id,
        "source_audio_sha256": source_sha,
        "source_frames": source_frames,
        "start_frame": 0,
        "end_frame": end,
        "payload_float32_sha256": pcm_sha,
        "scope": "첫 원음의 ASR 최대 구간 이내 PCM만 워밍업. 평가 입력은 전체 원음 유지.",
    }
    if warmup_manifest is not None:
        metadata["manifest_sha256"] = warmup_manifest_sha256
    return warmup, metadata


def microphone_metadata(device, seconds, reference, *, browser, native, chunk_ms):
    """입력 경로마다 수집 시작 시계와 측정 범위를 기록한다."""
    if browser:
        capture = "브라우저 AudioWorklet"
        clock = "RP5 시계로 보정한 첫 블록 종료와 서버 수신 중 이른 시각에서 블록 길이를 뺀 시각"
    else:
        capture = "RP5 ALSA"
        clock = "arecord 시작 직전 시각"
    boundary = "native endpoint·EOF" if native else "VAD 구간·EOF"
    return {
        "input": {
            "kind": "microphone",
            "source": "browser" if browser else "alsa",
            "device": device,
            "duration_limit_s": seconds,
            "reference": reference,
            "clock_scope": f"{clock}과 16kHz 프레임 기준. 하드웨어 ADC·음향 단어 시각 미계측.",
        },
        "scope": f"{capture} 16kHz·모노 PCM16, {chunk_ms}ms 수집과 동시 추론. "
        f"확정 기준은 {boundary}. 지연은 수집 프레임 기준이며 하드웨어 ADC 시각 미계측.",
    }


def run(
    root,
    config_path,
    manifest,
    output,
    vad_model,
    *,
    adapter_factory=None,
    vad_factory=None,
    start_signal=None,
    warmup_manifest=None,
    microphone_device=None,
    browser_microphone_socket=None,
    microphone_seconds=120,
    stop_signal=None,
    reference="",
    input_gain=None,
    trace_input_gain=False,
    caption_runtime=None,
    caption_partial=None,
    compact_caption_log=False,
    compact_decoder_log=False,
    input_chunk_ms=100,
    native_result_on_decode=False,
    trace_transducer_stages=False,
    **settings,
):
    config = load_evaluation_config(config_path)
    family = config["model"]["family"]
    native = family in ONLINE_TRANSDUCERS
    if browser_microphone_socket and (
        not microphone_device or not start_signal or family != "zipformer" or input_chunk_ms != 80
    ):
        raise ValueError("브라우저 마이크는 예약 시작과 Zipformer 80ms 입력이 필요합니다.")
    if (
        input_chunk_ms not in ZIPFORMER_INPUT_CHUNK_MS
        or (input_chunk_ms != 100 and family != "zipformer")
        or (microphone_device and input_chunk_ms not in (80, 100))
    ):
        raise ValueError("Zipformer 마이크는 80ms 또는 100ms를 지원합니다.")
    if input_gain is not None and (
        input_gain not in INPUT_GAIN_POLICIES or family != "zipformer" or microphone_device
    ):
        raise ValueError("--input-gain은 Zipformer WAV 전용입니다.")
    if trace_input_gain and input_gain is None:
        raise ValueError("--trace-input-gain에는 --input-gain이 필요합니다.")
    a3n_hef = os.environ.get("EDGE_ASR_B4_H0_HEF")
    fast = settings.get("fast", False)
    trace_native = settings.get("trace_native", False)
    if caption_runtime is not None and (family != "zipformer" or fast):
        raise ValueError("--caption-runtime은 Zipformer 실시간 입력 전용입니다.")
    if caption_partial is not None and caption_runtime is None:
        raise ValueError("--caption-partial에는 --caption-runtime이 필요합니다.")
    if compact_caption_log and caption_partial is None:
        raise ValueError("--compact-caption-log에는 --caption-partial이 필요합니다.")
    if compact_decoder_log and (family != "zipformer" or microphone_device or fast):
        raise ValueError("--compact-decoder-log는 Zipformer WAV 1배속 전용입니다.")
    if fast and (not native or microphone_device or start_signal):
        raise ValueError("--fast는 예약 시작 없는 Transducer WAV 입력을 지원합니다.")
    if trace_native and not native:
        raise ValueError("--trace-native는 Transducer 전용입니다.")
    if (native_result_on_decode or trace_transducer_stages) and family != "zipformer":
        raise ValueError("native 결과 조회 정책과 단계 계측은 Zipformer 전용입니다.")
    if microphone_device and (
        not math.isfinite(microphone_seconds) or not 0 < microphone_seconds <= 600
    ):
        raise ValueError("마이크 입력 제한은 0초 초과 600초 이하입니다.")
    if native and (
        not config["model"].get("endpoint_silence_s") or config["audio"]["sample_rate_hz"] != 16000
    ):
        raise ValueError("Transducer 자막 재생에는 16kHz와 model.endpoint_silence_s가 필요합니다.")
    limits = Path("/proc/self/limits").read_text()
    if not limits_verified(limits):
        raise RuntimeError("thermal-run의 4GiB 주소 공간 제한이 필요합니다.")
    output.mkdir(parents=True, exist_ok=True)
    for name in (
        "worker.json",
        "jobs.jsonl",
        "stream",
        "native-tokens.jsonl",
        "input-gain.jsonl",
        "captions.jsonl",
    ):
        if (output / name).exists():
            raise FileExistsError(f"기존 실행을 덮어쓰지 않습니다: {output / name}")
    info = {
        "schema_version": 1,
        "kind": REPLAY_KINDS.get(family, QWEN_REPLAY_KIND),
        "status": "preparing",
        "process_id": os.getpid(),
        **source_revision(root),
        "config": config,
        "config_sha256": digest(config_path),
        "settings": settings,
        "input_pacing": "unpaced" if fast else "realtime",
        "input_chunk_ms": input_chunk_ms,
        "limits": limits,
        "environment": environment(),
        "telemetry": {},
        "warmup": [],
        "engine_ttft_s": None,
        "acoustic_word_latency_s": None,
        "scope": "1배속 입력과 추론 동시 진행. 접두 PCM 재전사·음성 KV 재계산. 선택적 고정 text prefix KV 유지·GGUF 토큰 배포를 지원하며 음향 단어 시각은 미계측.",
    }
    if native:
        info["scope"] = (
            "Transducer 상태를 유지하며 증분 처리. 엔진의 무음 endpoint와 EOF에서 확정. 이벤트 시각은 서버 발행 기준."
        )
    elif family in {"sensevoice", "whisper"}:
        info["scope"] = (
            "Silero VAD와 제한된 접두 PCM 창을 사용해 부분·확정 전사를 요청. 이벤트 시각은 서버 발행 기준."
        )
    if fast:
        info["scope"] = (
            f"대기 없는 {input_chunk_ms}ms 순차 공급. 발행 시각·큐·발열은 1배속 성능이 아니다."
        )
    receipt = output / "worker.json"
    write_json(receipt, info)
    adapter = session = log = token_log = gain_log = gain = formatter = None
    try:
        if microphone_device:
            info.update(
                microphone_metadata(
                    microphone_device,
                    microphone_seconds,
                    reference,
                    browser=bool(browser_microphone_socket),
                    native=native,
                    chunk_ms=input_chunk_ms,
                )
            )
            audio, sources = None, []
        else:
            audio, sources, manifest_sha = prepare_track(
                root, manifest, gap_s=settings.get("gap_s", 1)
            )
            info.update(sources=sources, input_manifest_sha256=manifest_sha, audio=audio.metadata())
        warmup, info["warmup_input"] = prepare_warmup(
            root, manifest, warmup_manifest, settings, track=audio, sources=sources
        )
        vad = None
        if not native:
            vad = (
                vad_factory
                or (
                    lambda p: BoundedProbabilityVad(
                        K2SileroProbability(p),
                        threshold=settings.get("vad_threshold", 0.5),
                        max_speech_s=settings.get("vad_max_speech_s", 5),
                        min_silence_s=settings.get("vad_min_silence_s", 0.3),
                        short_span_s=settings.get("vad_short_span_s"),
                    )
                )
            )(vad_model)
            info["vad_model_sha256"] = digest(vad_model)
        adapter = (adapter_factory or create_adapter)(config["model"], 16000, root)
        if settings.get("token_stream", False) and (
            getattr(adapter, "supports_token_stream", False) is not True
        ):
            raise ValueError("--token-stream에는 token_callback_v1 별도 GGUF 빌드가 필요합니다.")
        info["model_files"] = {
            name: {"path": str(p), "sha256": digest(p)} for name, p in adapter.model_files.items()
        }
        info["model_metadata"] = deepcopy(adapter.metadata)
        info["model_load"] = {}
        if a3n_hef:
            expected_encoder = root / "models/zipformer-b3-20261130-01/encoder-a3n-v2.onnx"
            if (
                family != "zipformer"
                or adapter.model_files["encoder"].resolve() != expected_encoder.resolve()
                or "EDGE_ASR_B3_SPLIT_CPU" in os.environ
            ):
                raise ValueError("A3n 가속에는 고정 B4-H0 Encoder와 장치 실행이 필요합니다.")
        with measure_process(info["model_load"], sample_device=True):
            capture = capture_native_stderr(info["model_load"]) if a3n_hef else nullcontext()
            with capture:
                adapter.load()
        if a3n_hef and "B3 Hailo loaded a3n" not in info["model_load"]["native_stderr"]:
            raise RuntimeError("A3n Hailo 장치 초기화를 확인하지 못했습니다.")
        for phase in ["first_inference", *["warmup"] * config["evaluation"]["warmup_runs"]]:
            row = {"phase": phase, "status": "failed"}
            info["warmup"].append(row)
            with measure_process(row):
                try:
                    if a3n_hef:
                        row["a3n_calls"] = 0

                        def decode_a3n(decode, stream):
                            decode(stream)
                            row["a3n_calls"] += 1

                        text = adapter.transcribe(warmup, on_decode=decode_a3n)
                        if not row["a3n_calls"]:
                            raise RuntimeError("워밍업에서 A3n 장치 호출이 완료되지 않았습니다.")
                    else:
                        text = adapter.transcribe(warmup)
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError("첫 추론·워밍업 출력 오류")
                    row.update(status="success", hypothesis=text)
                finally:
                    row["adapter_result"] = deepcopy(getattr(adapter, "last_result_metadata", None))
        if a3n_hef:
            # 고정 그래프는 완료된 native decode마다 동기 A3n 호출 한 번을 거친다.
            info["audio_accelerator"] = {
                "device": "Hailo-8L",
                "boundary": "zipformer_a3n",
                "hef_sha256": digest(Path(a3n_hef)),
                "warmup_calls": [row["a3n_calls"] for row in info["warmup"]],
            }
        elif stack_hef := os.environ.get("EDGE_ASR_HAILO_CNN_STACK_HEF"):
            frame_counts = []
            for row in info["warmup"]:
                stderr = (row["adapter_result"] or {}).get("native_stderr", "")
                match = re.search(r"^edge_hailo_cnn_stack frames=([1-9]\d*) ", stderr, re.M)
                if not match:
                    raise RuntimeError(
                        "CNN HEF를 선택했지만 워밍업에서 Hailo 실행을 확인하지 못했습니다."
                    )
                frame_counts.append(int(match[1]))
            info["audio_accelerator"] = {
                "device": "Hailo-8L",
                "boundary": "cnn_stack",
                "hef_sha256": digest(Path(stack_hef)),
                "warmup_frames": frame_counts,
            }
        if caption_runtime is not None:
            from edge_asr.captions.format import CaptionFormatter

            formatter = CaptionFormatter(
                root / caption_runtime,
                output / "captions.jsonl",
                info["telemetry"],
                partial_policy=caption_partial,
                compact_log=compact_caption_log,
            )
            info["caption_display"] = formatter.metadata
        info["status"] = "preparing" if start_signal else "replaying"
        write_json(receipt, info)
        lock = Lock()
        log = (output / "jobs.jsonl").open("x", encoding="utf-8")

        if trace_native:
            token_log = (output / "native-tokens.jsonl").open("x", encoding="utf-8")

        if trace_input_gain:
            gain_log = (output / "input-gain.jsonl").open("x", encoding="utf-8")
        if input_gain is not None:
            gain = InputGain(
                input_gain, (lambda row: write_event(gain_log, row)) if gain_log else None
            )

        def emit(event):
            with lock:
                write_event(log, event)
                if event["type"] in ("token", "result") and event["displayed"]:
                    label = "생성중 " if event["type"] == "token" else ""
                    print(
                        f"{event['published_s']:.3f}s {label}{event['kind']} {event['segment_id']} {event.get('hypothesis') or event.get('error')}",
                        flush=True,
                    )
            if formatter is not None:
                formatter.submit(event)

        session_settings = {
            k: v
            for k, v in settings.items()
            if k
            not in (
                "gap_s",
                "vad_threshold",
                "vad_max_speech_s",
                "vad_min_silence_s",
                "vad_short_span_s",
                "defer_provisional_punctuation",
                "warmup_max_s",
                "fast",
                "trace_native",
            )
        }
        session = (
            TransducerSession(
                adapter,
                emit,
                info["telemetry"],
                frames=len(audio.samples) if audio else None,
                trace=(lambda row: write_event(token_log, row)) if token_log else None,
                input_gain=gain,
                retain_partial_text=False,
                result_on_decode=native_result_on_decode,
                trace_stages=trace_transducer_stages,
            )
            if native
            else CaptionSession(
                adapter,
                vad,
                len(audio.samples) if audio else None,
                emit,
                info["telemetry"],
                **session_settings,
            )
        )
        paced = {
            "chunk_ms": input_chunk_ms,
            "queue_capacity_chunks": math.ceil(1000 / input_chunk_ms),
            "drain_timeout_s": settings.get("drain_timeout_s", 30),
        }

        def start_gate():
            info["status"] = "ready"
            write_json(receipt, info)
            deadline = time.perf_counter() + 180
            while not start_signal.exists():
                if browser_microphone_socket:
                    check_browser_stop(stop_signal)
                if time.perf_counter() > deadline:
                    raise TimeoutError("청취 화면의 시작 요청을 180초 동안 받지 못했습니다.")
                time.sleep(0.02)
            request = read_json(start_signal)
            target = request["start_monotonic_s"]
            if not isinstance(target, (int, float)) or not math.isfinite(target):
                raise ValueError("유한한 예약 시작 시각이 필요합니다.")
            earliest = -3 if browser_microphone_socket else 0
            if not earliest <= target - time.perf_counter() <= 10:
                raise ValueError("예약 시작 시각은 현재부터 10초 이내여야 합니다.")
            if browser_microphone_socket:
                info["input"]["browser_capture"] = request["browser_capture"]
            time.sleep(max(0, target - time.perf_counter()))

        def started(t0):
            write_json(output / "clock.json", {"t0_monotonic_s": t0 / 1e9})
            info["status"] = "replaying"
            write_json(receipt, info)

        info["replay_resources"] = {}
        with measure_process(info["replay_resources"], sample_device=True):
            if microphone_device:
                from edge_asr.browser_microphone import BrowserInput
                from edge_asr.microphone import record

                stream = session.start_stream()
                source = (
                    BrowserInput(browser_microphone_socket)
                    if browser_microphone_socket
                    else nullcontext()
                )
                with source as browser:
                    audio = record(
                        microphone_device,
                        microphone_seconds,
                        output,
                        info["telemetry"],
                        lambda pcm, start, end: session.accept_at(stream, pcm, start, end),
                        start_gate=start_gate if start_signal else None,
                        on_start=started,
                        on_update=lambda: write_json(receipt, info),
                        stop_signal=stop_signal,
                        chunk_ms=input_chunk_ms,
                        browser=browser,
                        browser_timing=lambda: info["input"]["browser_capture"],
                    )
                sources = [
                    {
                        "id": "microphone",
                        "reference": reference,
                        "audio_sha256": audio.sha256,
                        "start": 0,
                        "end": len(audio.samples),
                    }
                ]
                info.update(sources=sources, audio=audio.metadata(), status="draining")
                write_json(receipt, info)
                hypothesis = session.finish_stream(stream)
            elif fast:
                hypothesis = run_unpaced(session, audio, paced["chunk_ms"], info["telemetry"])
            else:
                hypothesis = run_paced(
                    session,
                    audio,
                    paced,
                    output / "stream",
                    info["telemetry"],
                    chunk_handler=session.accept_at,
                    start_gate=start_gate if start_signal else None,
                    on_start=started if start_signal else None,
                    compact_decoder_log=compact_decoder_log,
                )
                if compact_decoder_log:
                    info["telemetry"]["decoder_log_encoding"] = "previous_partial_text_v1"
            if formatter is not None:
                info["caption_display"] = formatter.finish()
                formatter = None
        info.update(
            hypothesis=hypothesis,
            **session_snapshot(session),
            vad=vad.metadata() if vad else None,
            vad_probability=vad.probability.metadata()
            if vad and hasattr(vad.probability, "metadata")
            else None,
            inference_queue_peak=None if native else session.worker.queue_peak,
        )
        # 원시 부분 가설은 jobs에서 한 줄씩 읽는다. segment_end는 본문 집계에서 제외된다.
        jobs = output / "jobs.jsonl"
        events = (lambda: iter_jsonl(jobs)) if native else read_events(jobs)
        collect_completed_metrics(
            info, session, events, sources, hypothesis, token_stream=settings.get("token_stream")
        )
    except Exception as error:
        info.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        if microphone_device and info["telemetry"].get("captured_frames") and not info.get("audio"):
            try:
                info["audio"] = load_audio(output / "recording.wav", 16000).metadata()
            except (OSError, ValueError, EOFError) as capture_error:
                info["recording_error"] = str(capture_error)
    finally:
        if formatter is not None:
            info["caption_display"] = formatter.finish()
        if session is not None:
            if not native:
                session.close()
            info.update(
                **session_snapshot(session),
                skipped_silence=session.skipped,
                token_timings=list(session.token_timings.values()),
            )
        worker_done = native or session is None or not session.worker.thread.is_alive()
        if adapter is not None and worker_done:
            adapter.close()
        if log is not None and worker_done:
            log.close()
        if token_log is not None:
            token_log.close()
        if gain_log is not None:
            gain_log.close()
        if gain is not None:
            info["input_gain"] = {**gain.metadata(), "trace": trace_input_gain}
        write_json(receipt, info)
    return info


def main():
    args = vars(argument_parser().parse_args())
    root = Path(__file__).resolve().parents[2]
    result = run(
        root,
        args.pop("config").resolve(),
        args.pop("manifest").resolve(),
        args.pop("output").resolve(),
        args.pop("vad_model").resolve(),
        **args,
    )
    return 0 if result["status"] == "completed" else 1
