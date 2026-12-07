"""Build compact comparison data offline from immutable replay receipts."""

import argparse
import hashlib
import json
import re
import tomllib
from pathlib import Path

from edge_asr.artifacts import digest, read_jsonl, write_json
from edge_asr.captions.stability import summarize as caption_stability
from edge_asr.metrics import character_errors, distribution, normalize
from edge_asr.viewer.analysis import source_metrics, visible
from edge_asr.viewer.boundary_errors import aligned_edits, word_display_delays
from edge_asr.viewer.onsets import annotated_words

SCOPES = {
    "cer": "ko_cer_v1 · 전체 연결 확정",
    "substitutions": "ko_cer_v1 · 전체 연결 확정",
    "insertions": "ko_cer_v1 · 전체 연결 확정",
    "deletions": "ko_cer_v1 · 전체 연결 확정",
    "first_body": "파일 시작 → 유일 귀속 본문 발행",
    "track_first": "전체 트랙 시작 → 첫 본문 발행",
    "final_delay": "파일 끝 → 유일 귀속 원본 확정",
    "word_delay": "주석 공통 단어 끝 → 본문 발행",
    "decode_p50": "native decode 호출",
    "decode_p95": "native decode 호출",
    "decode_p99": "native decode 호출",
    "rtf": "대기 없는 전체 공급·배출 / 음원 길이",
    "elapsed": "전체 공급·배출",
    "cpu": "재생 주 프로세스 (4코어 기준)",
    "rss": "재생 주 프로세스 관측 최대 RSS",
    "temperature": "공급·배출 중 1Hz 최대 온도",
    "clock": "공급·배출 중 실제 ARM 클럭 평균",
    "revision": "같은 구간의 정규화 부분 자막 수정",
}


def metric(key, value, n=None, scope=None):
    return {"value": value, "n": n, "scope": scope or SCOPES[key]}


def scope_hash(sources):
    rows = [
        [row[k] for k in ("id", "audio_sha256", "start", "end", "reference")] for row in sources
    ]
    return hashlib.sha256(
        json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def read(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def reduce_series(rows, limit=180):
    if len(rows) <= limit:
        return rows
    # 시간순 첫/마지막 표본은 항상 남기며 전체 수치의 peak는 원본에서 계산한다.
    return [rows[round(i * (len(rows) - 1) / (limit - 1))] for i in range(limit)]


def cpu_series(points):
    """4코어 전체의 사용 비율. 관측 프로세스나 스레드가 종료된 표본의 차분은 생략한다."""
    return reduce_series(
        [
            [round(after, 3), 25 * sum(new[k] - old[k] for k in old) / (after - before)]
            for (before, old), (after, new) in zip(points, points[1:])
            if after > before and old.keys() <= new.keys()
        ]
    )


def cumulative_distribution(values):
    values = sorted(values)
    return reduce_series([[100 * i / len(values), v] for i, v in enumerate(values, 1)], limit=101)


def evidence(run, entry, annotation=None):
    path = run / "worker.json"
    receipt = read(path)
    if receipt is None:
        return {**entry, "status": "unavailable", "metrics": {}, "conditions": {}}, {}
    guard = read(run / "execution.json", {}) or {}
    stats = receipt.get("telemetry") or {}
    environment = receipt.get("environment") or {}
    model = receipt.get("config", {}).get("model", {})
    score = receipt.get("final_transcript_score") or {}
    settings = receipt.get("settings", {})
    warmup = receipt.get("warmup_input") or {}
    audio, sources = receipt.get("audio") or {}, receipt.get("sources") or []
    if not score and entry.get("stage") == "B9" and receipt.get("status") == "completed":
        score = character_errors(
            " ".join(s["reference"] for s in sources), receipt.get("hypothesis") or ""
        )
    kind = receipt.get("kind")
    mode = receipt.get("input_pacing")
    if mode is None and kind in {"qwen3_paced_partial_replay", "transducer_paced_replay"}:
        mode = "realtime"
    session = receipt.get("replay_resources") or {}
    elapsed = stats.get("replay_elapsed_s")
    cpu = session.get("process_cpu_s")
    rss = session.get("resources", {}).get("rss_observed_max_mib")
    cpu_scope, rss_scope = SCOPES["cpu"], SCOPES["rss"]
    if kind == "hybrid_paced_replay":
        cpu_scope = "Hybrid 부모·LIVE·REFINE 워커 CPU (4코어 기준)"
        rss_scope = "Hybrid 프로세스 RSS 합 · 공유 페이지 중복 가능"
    elif cpu is not None and stats.get("producer_cpu_s") is not None:
        cpu += stats["producer_cpu_s"]
        cpu_scope = "Edge 재생 주 프로세스·PCM producer CPU (4코어 기준)"
    t0_ns = stats.get("t0_monotonic_ns")
    thermal_path = run / "thermal.jsonl"
    heat = read_jsonl(thermal_path) if t0_ns and elapsed and thermal_path.is_file() else []
    t0 = (t0_ns or 0) / 1e9
    heat = [r for r in heat if t0 <= r["monotonic_s"] <= t0 + elapsed]
    temperatures = [r["temperature_mc"] / 1000 for r in heat if r["temperature_mc"] is not None]
    clocks = [r["arm_clock_hz"] / 1e6 for r in heat if r.get("arm_clock_hz")]
    therm_series = [
        [
            round(r["monotonic_s"] - t0, 3),
            None if r["temperature_mc"] is None else r["temperature_mc"] / 1000,
            None if not r.get("arm_clock_hz") else r["arm_clock_hz"] / 1e6,
        ]
        for r in heat
    ]
    details = {"thermal": reduce_series(therm_series), "sources": [], "rss": [], "cpu": []}
    for samp in session.get("resources", {}).get("rss_samples", []):
        if elapsed and t0 <= samp["monotonic_s"] <= t0 + elapsed:
            details["rss"].append([round(samp["monotonic_s"] - t0, 3), samp["rss_mib"]])
    if kind == "hybrid_paced_replay" and t0 and (run / "process-resources.jsonl").is_file():
        observations = [
            (row["at_ns"] / 1e9 - t0, row["roles"])
            for row in read_jsonl(run / "process-resources.jsonl")
            if elapsed and t0 <= row["at_ns"] / 1e9 <= t0 + elapsed
        ]
        details["rss"] = [
            [round(at, 3), sum(s["sample"]["rss_mib"] for s in roles.values() if s["sample"])]
            for at, roles in observations
        ]
        details["cpu"] = cpu_series(
            [
                (at, {r: s["sample"]["cpu_s"] for r, s in roles.items() if s["sample"]})
                for at, roles in observations
            ]
        )
    elif elapsed and (run / "threads.jsonl").is_file():
        details["cpu"] = cpu_series(
            [
                (
                    row["at_monotonic_s"] - t0,
                    {
                        (tid, s["start_ticks"]): s["cpu_ticks"] / row["clock_ticks_per_second"]
                        for tid, s in row["threads"].items()
                    },
                )
                for row in read_jsonl(run / "threads.jsonl")
                if row.get("clock_ticks_per_second")
                and row.get("threads")
                and row.get("at_monotonic_s") is not None
                and t0 <= row["at_monotonic_s"] <= t0 + elapsed
            ]
        )
    details["cpu_scope"] = (
        "Hybrid 전체 워커" if kind == "hybrid_paced_replay" else "Edge 주 작업자의 관측 스레드"
    )
    details["rss"] = reduce_series(details["rss"])
    detail_scope = receipt.get("caption_scope", "원음별 유일 귀속 확정")
    word = None
    track_first = None
    stability = receipt.get("caption_stability") or {}
    if (
        (run / "jobs.jsonl").is_file()
        and mode == "realtime"
        and receipt.get("status") == "completed"
    ):
        events = read_jsonl(run / "jobs.jsonl")
        track_first = min(
            (
                e["published_s"]
                for e in events
                if visible(e)
                and normalize(e["hypothesis"])
                and e.get("display_phase") != "terminal"
            ),
            default=None,
        )
        if not stability and kind == "hybrid_paced_replay":
            stability = caption_stability(
                row for row in events if row.get("display_phase") != "terminal"
            )
        if annotation:
            try:
                words = annotated_words(annotation, sources, 16000)
                if words:
                    word = word_display_delays(words, events, 16000)
            except (FileNotFoundError, ValueError) as error:
                details["annotation_error"] = str(error)
        rows = source_metrics(sources, events)["rows"] if kind != "hybrid_paced_replay" else []
        for row in rows:
            text = row["final_hypothesis"]
            scored = None if row["ambiguous_final"] else character_errors(row["reference"], text)
            edit = None
            if scored and scored["reference_characters"] <= 512 and len(text) <= 1024:
                ref, hyp = scored["normalized_reference"], scored["normalized_hypothesis"]
                _, operations = aligned_edits(ref, hyp)
                edit = {"reference": ref, "hypothesis": hyp, "operations": operations}
            details["sources"].append(
                {
                    key: row[key]
                    for key in ("id", "first_s", "first4_s", "file_end_s", "max_growth_gap_s")
                }
                | {
                    "cer": scored["cer"] if scored else None,
                    "ambiguous": row["ambiguous_final"],
                    "edits": edit,
                }
            )
    detail = details["sources"]
    first = distribution([r["first_s"] for r in detail if r["first_s"] is not None])
    # source_metrics로 유일 귀속 여부가 검증된 행의 마지막 확정만 사용한다.
    finals = distribution(
        [r["file_end_s"] for r in detail if r["file_end_s"] is not None and not r["ambiguous"]]
    )
    decode = receipt.get("partial_scheduler", {}).get("decode_step_s") or {}
    metrics = {
        key: metric(key, score.get(key), score.get("reference_characters"))
        for key in ("cer", "substitutions", "insertions", "deletions")
    }
    metrics.update(
        first_body=metric("first_body", first["p95"], first["n"]),
        track_first=metric("track_first", track_first, 1 if track_first is not None else 0),
        revision=metric(
            "revision",
            stability.get("normalized_revisions"),
            scope="누적 트랙 자막 수정" if kind == "hybrid_paced_replay" else SCOPES["revision"],
        ),
        final_delay=metric("final_delay", finals["p95"], finals["n"]),
        rtf=metric(
            "rtf",
            elapsed / audio["duration_s"]
            if mode == "unpaced" and elapsed and audio.get("duration_s")
            else None,
        ),
        elapsed=metric("elapsed", elapsed, scope=f"전체 공급·배출 · {mode}"),
        cpu=metric(
            "cpu", 25 * cpu / elapsed if cpu is not None and elapsed else None, scope=cpu_scope
        ),
        rss=metric("rss", rss, scope=rss_scope),
        temperature=metric("temperature", max(temperatures, default=None), len(temperatures)),
        clock=metric("clock", sum(clocks) / len(clocks) if clocks else None, len(clocks)),
    )
    for point in ("p50", "p95", "p99"):
        key = f"decode_{point}"
        metrics[key] = metric(
            key,
            decode[point] * 1000 if decode.get(point) is not None else None,
            decode.get("n"),
        )
    if word:
        values = [r["delay_s"] for r in word["observations"]]
        delay = distribution(values, include_p99=True)
        keys = sorted(
            (r["source"], r["word_index"], r["audio_end_frame"]) for r in word["observations"]
        )
        metrics["word_delay"] = metric(
            "word_delay", delay["p95"], delay["n"], "단어 주석 · 해당 실행의 일치어 끝 → 표시"
        ) | {"sample_key": hashlib.sha256(repr(keys).encode()).hexdigest()}
        details["word_distribution"] = cumulative_distribution(values)
        details["word_percentiles"] = delay
    first_values = [r["first_s"] for r in detail if r["first_s"] is not None]
    final_values = [
        r["file_end_s"] for r in detail if r["file_end_s"] is not None and not r["ambiguous"]
    ]
    details.update(
        source_scope=detail_scope,
        model_files=receipt.get("model_files", {}),
        worker_sha256=digest(path),
        config=receipt.get("config_file") or receipt.get("config_sha256"),
        model_settings=model,
        guard={
            key: guard[key]
            for key in ("status", "limit_verified", "evaluation_scope")
            if key in guard
        },
        decode_windows=receipt.get("partial_scheduler", {}).get("decode_5min_s"),
        first_distribution=cumulative_distribution(first_values),
        first_percentiles=distribution(first_values, include_p99=True),
        final_distribution=cumulative_distribution(final_values),
        final_percentiles=distribution(final_values, include_p99=True),
    )
    return {
        **entry,
        "status": receipt.get("status"),
        "complete_input": bool(stats.get("complete")),
        "kind": kind,
        "mode": mode,
        "model": model.get("family"),
        "role": entry.get("role")
        or (
            "운영"
            if "운영" in entry.get("title", "") or "Edge ASR V1" in entry.get("title", "")
            else "비교"
        ),
        "threads": model.get("num_threads"),
        "quantization": model.get("quantization")
        or ("INT8" if model.get("family", "").startswith(("zipformer", "hybrid")) else None),
        "engine": environment.get("runtime") or None,
        "source_commit": receipt.get("source_commit"),
        "npu": receipt.get("audio_accelerator", {}).get("device")
        if receipt.get("audio_accelerator")
        else None,
        "audio_s": audio.get("duration_s"),
        "conditions": {
            "pcm": audio.get("sha256"),
            "sources": scope_hash(sources) if sources else None,
            "pacing": mode,
            "input_chunk_ms": receipt.get("input_chunk_ms"),
            "trace_native": settings.get("trace_native"),
            "gap_s": settings.get("gap_s"),
            "cpu_max_khz": entry.get("cpu_max_khz") or settings.get("cpu_max_khz"),
            "normalization": score.get("normalization"),
            "warmup_pcm": warmup.get("pcm_sha256") or warmup.get("payload_float32_sha256"),
            "warmup_passes": warmup.get("passes")
            or (len(receipt["warmup"]) if receipt.get("warmup") else None)
            or (1 if kind == "hybrid_paced_replay" else None),
        },
        "metrics": metrics,
    }, details


def compare(baseline, candidates):
    pairs = []
    for candidate in candidates:
        mismatch = [
            key
            for key in ("pcm", "sources", "pacing", "gap_s", "cpu_max_khz", "normalization")
            if baseline["conditions"].get(key) is None
            or baseline["conditions"].get(key) != candidate["conditions"].get(key)
        ]
        mismatch.extend(
            key
            for key in ("warmup_pcm", "warmup_passes", "trace_native")
            if baseline["conditions"].get(key) is not None
            and candidate["conditions"].get(key) is not None
            and baseline["conditions"][key] != candidate["conditions"][key]
        )
        deltas, metric_limits = {}, {}
        for key, old in baseline["metrics"].items():
            new = candidate["metrics"].get(key, {})
            if mismatch or old["value"] is None or new.get("value") is None:
                continue
            if old["scope"] != new["scope"]:
                metric_limits[key] = "scope"
                continue
            if old["n"] != new.get("n") or old.get("sample_key") != new.get("sample_key"):
                metric_limits[key] = "samples"
                continue
            # 상한이 같아도 실제 평균 동작점 차이는 CPU·온도·속도 비교에 남긴다.
            a = baseline["metrics"].get("clock", {}).get("value")
            b = candidate["metrics"].get("clock", {}).get("value")
            if key not in {"cer", "substitutions", "insertions", "deletions"} and (
                a is None or b is None or abs(a - b) > 50
            ):
                metric_limits[key] = "clock"
                continue
            deltas[key] = {
                "delta": new["value"] - old["value"],
                "relative_change": (new["value"] - old["value"]) / old["value"]
                if old["value"]
                else None,
            }
        pairs.append(
            {
                "id": candidate["id"],
                "warnings": mismatch,
                "metric_limits": metric_limits,
                "deltas": deltas,
            }
        )
    return pairs


def build(root, collection):
    from edge_asr.viewer.runs import Library, digest_text

    library = Library(root, [], [], [], collection=collection)
    items = library.catalog(include_listening=False)
    metadata = tomllib.loads(collection.read_text()).get("studio", {})
    configured = metadata.get("runs", {})
    rows, details = [], {}
    known = {row["name"] for row in items["runs"]}
    pending = items["runs"] + [
        {"id": digest_text(str((root / name).resolve()))[:16], "name": name}
        for name in configured
        if name not in known
    ]
    for row in pending:
        name = row["name"]
        tags = configured.get(name, {})
        dates = re.search(r"20\d{6}", name)
        phase = re.search(r"zipformer-(b\d+[ab]?(?:-\d)?)-20", name)
        cpufreq = re.search(r"[-/](1500000|2400000)-", name)
        stage = (
            phase[1].upper()
            if phase
            else "B9"
            if "/hybrid-b9-" in name
            else "Qwen"
            if "/opt3/" in name
            else "모델 비교"
        )
        cap = (
            int(cpufreq[1])
            if cpufreq
            else 1500000
            if stage in {"B9", "B1", "B3", "B4", "B6A"}
            else None
        )
        entry = {
            **row,
            "stage": stage,
            "date": dates[0] if dates else None,
            "cpu_max_khz": cap,
            **tags,
        }
        annotation = metadata.get("annotations", {}).get(row.get("dataset"))
        record, extra = evidence(root / name, entry, root / annotation if annotation else None)
        rows.append(record)
        details[row["id"]] = extra
    for key, row in metadata.get("summaries", {}).items():
        rows.append(
            {
                "id": key,
                "title": row["title"],
                "name": row["report"],
                "stage": row["stage"],
                "status": "summary",
                "report": row["report"],
                "conditions": {},
                "metrics": {},
            }
        )
    return {"schema_version": 1, "items": rows, "details": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, build(root, args.collection))
