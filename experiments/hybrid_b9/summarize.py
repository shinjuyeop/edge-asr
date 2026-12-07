"""RP5의 저장 실행만 읽어 Hybrid B9의 공통 범위와 모델별 범위를 구분한다."""

import argparse
from collections import Counter
from pathlib import Path

from edge_asr.artifacts import digest, iter_jsonl, read_json_if_present, write_json
from edge_asr.captions.sidecar import iter_caption_events
from edge_asr.captions.stability import prefix_length
from edge_asr.captions.stability import summarize as stability
from edge_asr.metrics import character_errors, distribution, normalize
from edge_asr.tools.reports.stream_parity import compare as stream_parity
from edge_asr.viewer.analysis import visible
from edge_asr.viewer.boundary_errors import aligned_edits, word_display_delays
from edge_asr.viewer.continuity import continuity
from edge_asr.viewer.indexer import scope_hash
from edge_asr.viewer.onsets import annotated_words
from experiments.zipformer_b7.evaluate import counts, positions, score

SUITES = ("smoke", "pilot", "paired", "onset", "fixed100", "seoul8", "reading4", "cv24", "long5")
SYSTEMS = ("edge", "live", "full")
ROOT = Path(__file__).resolve().parents[2]


def accuracy(reference, worker, display):
    hypothesis = worker["hypothesis"]
    summary = worker.get("final_transcript_score") or character_errors(reference, hypothesis)
    ref, hyp = (summary[f"normalized_{key}"] for key in ("reference", "hypothesis"))
    if (normalize(reference), normalize(hypothesis)) != (ref, hyp):
        raise ValueError("종료 CER와 저장 본문이 일치하지 않습니다.")
    anchor, operations = aligned_edits(ref, hyp)
    errors_by_pos = Counter((kind, i) for kind, i, _ in operations)
    if len(operations) != summary["errors"]:
        raise ValueError("저장 CER와 정렬 기반 편집 수가 다릅니다.")
    per_source, exact_spans, lo = [], [], 0
    for item in worker["sources"]:
        text = normalize(item["reference"])
        hi = lo + len(text)
        deleted = sum(errors_by_pos["D", i] for i in range(lo, hi))
        first_delete = 0
        while lo + first_delete < hi and errors_by_pos["D", lo + first_delete]:
            first_delete += 1
        row = {
            "id": item["id"],
            "characters": len(text),
            "leading_deletions": first_delete,
            "empty_aligned": bool(text and deleted == len(text)),
            "deletions": deleted,
            "substitutions": sum(errors_by_pos["S", i] for i in range(lo, hi)),
            "insertions": (
                sum(errors_by_pos["I", i] for i in range(lo, hi))
                + (errors_by_pos["I", hi] if hi == len(ref) else 0)
                if text
                else None
            ),
        }
        if text and not any(row[key] for key in ("deletions", "substitutions", "insertions")):
            exact_spans.append((lo, hi))
        per_source.append(row)
        lo = hi
    # 띄어쓰기는 정확한 원음 내부, 구두점은 대응 좌표가 있는 문말도 포함한다.
    allowed = {i for lo, hi in exact_spans for i in range(lo + 1, hi)}
    observed_positions = set(anchor)
    mark_positions = allowed | {hi for _, hi in exact_spans if hi in observed_positions}
    ref_space, ref_marks = positions(reference)
    display_space, display_marks = positions(display)
    if normalize(display) != hyp:
        raise ValueError("표시 문자가 최종 원문과 일치하지 않습니다.")
    spacing = counts(
        ref_space & allowed, {anchor[j] for j in display_space if anchor[j] in allowed}
    )
    punctuation = counts(
        {(i, mark) for i, mark in ref_marks if i in mark_positions},
        {(anchor[j], mark) for j, mark in display_marks if anchor[j] in mark_positions},
    )
    return {
        "final": {k: v for k, v in summary.items() if not k.startswith("normalized_")},
        "cases_scope": "전체 연속 전사의 정답 문자 좌표 정렬. 반복 구절의 귀속은 모호할 수 있음.",
        "cases": per_source,
        "typography": {
            "scope": "어휘가 일치한 원음. 띄어쓰기는 내부, 구두점은 대응 좌표가 있는 문말까지 포함.",
            "exact_sources": len(exact_spans),
            "eligible_spacing_positions": len(allowed),
            "eligible_punctuation_positions": len(mark_positions),
            "spaces": score(spacing),
            "punctuation": score(punctuation),
        },
    }


def hybrid_corrections(rows):
    delays, removed, previous = [], [], ""
    for row in rows:
        current = normalize(row.get("hypothesis") or "")
        span = row.get("refine_audio_span_s")
        if span and (count := len(previous) - prefix_length(previous, current)):
            removed.append(count)
            delays.append(row["published_s"] - span[1])
        previous = current
    return {
        "scope": "REFINE 출력으로 표시 본문의 접두부 밖 문자가 철회된 경우. 해당 REFINE 입력 범위 끝부터 발행까지.",
        "delay_from_refine_input_end_s": distribution(delays, include_p99=True),
        "retracted_suffix_characters": sum(removed),
    }


def resources(run, worker, guard):
    telemetry = worker["telemetry"]
    elapsed = telemetry["replay_elapsed_s"]
    phase = worker["replay_resources"]
    cpu = phase["process_cpu_s"] + (telemetry.get("producer_cpu_s") or 0)
    t0 = telemetry["t0_monotonic_ns"] / 1e9
    heat = [
        row for row in iter_jsonl(run / "thermal.jsonl") if t0 <= row["monotonic_s"] <= t0 + elapsed
    ]
    temperature = distribution(
        [row["temperature_mc"] / 1000 for row in heat if row.get("temperature_mc") is not None]
    )
    clock = distribution([row["arm_clock_hz"] / 1e6 for row in heat if row.get("arm_clock_hz")])
    is_hybrid = worker["kind"] == "hybrid_paced_replay"
    mem = phase["resources"]
    if is_hybrid:
        rss_rows = iter_jsonl(run / "process-resources.jsonl")
        rss = [
            sum(p["sample"]["rss_mib"] for p in row["roles"].values() if p["sample"])
            for row in rss_rows
            if t0 <= row["at_ns"] / 1e9 <= t0 + elapsed
        ]
    else:
        rss = [
            row["rss_mib"]
            for row in mem["rss_samples"]
            if row["rss_mib"] is not None and t0 <= row["monotonic_s"] <= t0 + elapsed
        ]
    return {
        "elapsed_s": elapsed,
        "rtf": elapsed / worker["audio"]["duration_s"]
        if worker["input_pacing"] == "unpaced"
        else None,
        "cpu_s": cpu,
        "cpu_4core_pct": 25 * cpu / elapsed,
        "cpu_scope": "Hybrid 부모 및 LIVE/REFINE 워커" if is_hybrid else "Edge 재생과 PCM producer",
        "rss_scope": mem.get("scope", "Edge 재생 프로세스. 별도 PCM producer 제외."),
        "rss_start_mib": rss[0] if rss else None,
        "rss_peak_mib": max(rss, default=None),
        "rss_last_mib": rss[-1] if rss else None,
        "temp_c": temperature,
        "guard_start_temp_c": guard["before"]["temperature_mc"] / 1000
        if (guard.get("before") or {}).get("temperature_mc") is not None
        else None,
        "clock_mhz": clock,
        "thermal_limit_samples": sum(bool(r.get("current_limits")) for r in heat),
        "temp_warning_samples": sum((r.get("temperature_mc") or 0) >= 80000 for r in heat),
        "clock_cap_verified": guard.get("limit_verified"),
        "operational_valid": guard.get("operational_valid"),
        "controlled_temperature_admission": guard.get("control_valid"),
    }


def summarize_run(run, suite):
    worker, guard = (read_json_if_present(run / name) for name in ("worker.json", "execution.json"))
    if not worker or worker["status"] != "completed" or not guard:
        return {"status": (worker or {}).get("status", "missing"), "run": run.name}, None
    if guard["status"] != "completed" or not guard["operational_valid"]:
        return {
            "status": "guard_unverified",
            "guard_status": guard["status"],
            "run": run.name,
        }, None
    reference = " ".join(row["reference"] for row in worker["sources"])
    display = worker["hypothesis"]
    raw = list(iter_jsonl(run / "jobs.jsonl"))
    is_hybrid = worker["kind"] == "hybrid_paced_replay"
    rows = [row for row in raw if row.get("display_phase") != "terminal"]
    if (run / "captions.jsonl").is_file():
        formatted = {
            row["job_id"]: row["hypothesis"]
            for row in iter_caption_events(run / "captions.jsonl")
            if row.get("hypothesis")
        }
        display = " ".join(
            formatted.get(row["job_id"], row["hypothesis"])
            for row in rows
            if row["type"] == "result" and row["kind"] == "final" and row["status"] == "success"
        )
    result = accuracy(reference, worker, display)
    summary = result["final"]
    if is_hybrid:
        result["native_live"] = {
            k: v
            for k, v in worker["live_transcript_score"].items()
            if not k.startswith("normalized_")
        }
    else:
        result["native_live"] = None
    result["formatted_body_preserved"] = normalize(display) == normalize(worker["hypothesis"])
    e0 = ROOT / "data/evaluation/zipformer-e0-20261130-01"
    seoul = ROOT / "data/evaluation/longform-20261117-01/natural.jsonl"
    annotations = {"seoul8": seoul, "pilot": seoul, "paired": e0 / "natural-extra.jsonl"}
    word_stats = None
    delay = None
    if worker["input_pacing"] != "unpaced":
        words = (
            annotated_words(annotations[suite], worker["sources"], 16000)
            if suite in annotations
            else {}
        )
        elapsed = continuity(worker, rows, speech_words=words)
        word_stats = word_display_delays(words, rows, 16000) if words else None
        if word_stats:
            word_stats["first_visible_word_end_delay_s"] = distribution(
                [row["delay_s"] for row in word_stats["observations"]], include_p99=True
            )
        delay = {
            k: elapsed[k]
            for k in (
                "meaningful_first_s",
                "meaningful_four_s",
                "missing_first",
                "meaningful_fresh_gap_s",
                "annotated_speech_fresh_gaps",
            )
        }
        delay.update(
            first_track_body_s=next(
                (r["published_s"] for r in rows if visible(r) and normalize(r["hypothesis"])),
                None,
            ),
            word_delay={k: v for k, v in word_stats.items() if k != "observations"}
            if word_stats
            else None,
            per_file_final_s=elapsed["common_file_end_final_s"] if not is_hybrid else None,
            final_from_track_end_s=raw[-1]["published_s"] - worker["audio"]["duration_s"]
            if is_hybrid
            else None,
            refine_correction=hybrid_corrections(rows) if is_hybrid else None,
        )
    model = worker.get("model_metadata") or {}
    stats = worker["telemetry"]
    archive = run.resolve()
    return {
        "status": "completed",
        "run": run.name,
        "archive": str(archive.relative_to(ROOT) if archive.is_relative_to(ROOT) else archive),
        "worker_sha256": digest(run / "worker.json"),
        "source_commit": worker["source_commit"],
        "upstream_commit": worker.get("upstream_commit"),
        "driver_sha256": worker.get("driver_sha256"),
        "software": {
            "config": worker.get("config_file") or worker.get("config_sha256"),
            "config_model": worker["config"]["model"],
            "model_files": worker["model_files"],
            "runtime": worker["environment"]["runtime"],
            "python": worker["environment"]["python"],
            "ort_spin": model.get("ort_spin"),
            "caption_display": worker.get("caption_display"),
        },
        "conditions": {
            "pcm_sha256": worker["audio"]["sha256"],
            "ordered_sources_sha256": scope_hash(worker["sources"]),
            "manifest_sha256": worker["input_manifest_sha256"],
            "warmup_sha256": worker["warmup_input"].get("pcm_sha256")
            or worker["warmup_input"].get("payload_float32_sha256"),
            "warmup_passes": worker["warmup_input"].get("passes")
            or (len(worker["warmup"]) if "warmup" in worker else 1),
            "audio_s": worker["audio"]["duration_s"],
            "source_count": len(worker["sources"]),
            "pacing": worker["input_pacing"],
            "gap_s": worker["settings"]["gap_s"],
            "normalization": summary["normalization"],
        },
        "accuracy": result,
        "delays": delay,
        "stability": worker.get("caption_stability") or stability(rows),
        "resources": resources(run, worker, guard),
        "decode": worker["partial_scheduler"]["decode_step_s"],
        "decode_total_s": (worker.get("hybrid_stages") or {}).get("live", {}).get("decode_total_s")
        or worker["partial_scheduler"].get("decode_wall_s"),
        "hybrid_stages": worker.get("hybrid_stages"),
        "drop_count": stats.get("dropped_chunks"),
        "transport": {
            "feeder_frame_s": worker["settings"].get("frame_s")
            if is_hybrid
            else worker["input_chunk_ms"] / 1000,
            "feeder_max_lag_s": stats.get("max_source_pacing_slip_s")
            if is_hybrid and worker["input_pacing"] == "realtime"
            else max(stats.get("capture_lag_s_values") or [], default=None),
            "feeder_lag_scope": "Hybrid 부모 루프의 PCM 프레임 예정 끝 대비 지연"
            if is_hybrid
            else "Edge PCM 생산자 캡처 지연",
            "queue_wait_s": distribution(stats["queue_wait_s_values"], include_p99=True)
            if stats.get("queue_wait_s_values")
            else None,
        },
        "pipeline_complete": bool(stats["complete"] and worker["pipeline"]["complete"]),
        "planned_feeder_chunks": stats["planned_chunks"],
        "processed_feeder_chunks": stats["processed_chunks"],
        "failed_calls": worker["failed_calls"],
        "final_count": worker["final_count"],
    }, word_stats


def shared_words(observations):
    maps = {
        mode: {
            (r["source"], r["word_index"], r["audio_end_frame"]): r["delay_s"]
            for r in values["observations"]
        }
        for mode, values in observations.items()
        if values is not None
    }
    if set(maps) != set(SYSTEMS):
        return None
    shared = sorted(set.intersection(*(set(value) for value in maps.values())))
    return {
        "common_count": len(shared),
        "delays_s": {
            mode: distribution([values[k] for k in shared], include_p99=True)
            for mode, values in maps.items()
        },
    }


def refactor_pair(pair, suite):
    if not all((p / "worker.json").is_file() and (p / "execution.json").is_file() for p in pair):
        return None
    parity = stream_parity(pair)
    parity["checks"]["same_realtime"] = all(
        read_json_if_present(folder / "worker.json")["input_pacing"] == "realtime"
        for folder in pair
    )
    for key in ("pacing_modes", "source_commit"):
        del parity["checks"][key]
    captions = [
        [
            {
                k: v
                for k, v in row.items()
                if k not in {"published_s", "raw_published_s", "format_s"}
            }
            for row in iter_caption_events(p / "captions.jsonl")
        ]
        for p in pair
    ]
    result = [summarize_run(p, suite)[0] for p in pair]
    if not all(row["status"] == "completed" for row in result):
        return None
    measurements = []
    for row, folder in zip(result, pair, strict=True):
        measurements.append(
            {
                "resources": row["resources"],
                "decode": row["decode"],
                "delays": row["delays"],
                "worker_bytes": (folder / "worker.json").stat().st_size,
                "jobs_bytes": (folder / "jobs.jsonl").stat().st_size,
            }
        )
    return {
        "checks": parity["checks"],
        "native_tokens": parity["native_tokens"],
        "formatted_events": captions[0] == captions[1],
        "output_equivalent": all(parity["checks"].values()) and parity["native_tokens"] is True,
        "before": measurements[0],
        "after": measurements[1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--edge-initial", type=Path)
    parser.add_argument("--refactor", type=Path)
    parser.add_argument("--edge-untraced", type=Path)
    args = parser.parse_args()
    report = {"schema": 1, "baseline": "fb50b0d", "sets": {}}

    def primary(suite, mode, pace):
        name = f"{suite}-{mode}-{pace}"
        path = args.raw / name
        if mode == "edge" and args.edge_initial and not path.exists():
            return args.edge_initial / name
        return path

    for suite, pace in [(name, "paced") for name in SUITES] + [("pilot", "fast")]:
        runs, words = {}, {}
        for mode in SYSTEMS:
            path = primary(suite, mode, pace)
            runs[mode], words[mode] = summarize_run(path, suite)
        clean = [row["conditions"] for row in runs.values() if row["status"] == "completed"]
        report["sets"][f"{suite}-{pace}"] = {
            "matched_conditions": len(clean) == 3 and all(row == clean[0] for row in clean),
            "runs": runs,
            "word_display_on_three_way_intersection": shared_words(words),
        }
    if args.refactor:
        report["refactor"] = {
            suite: refactor_pair(
                [primary(suite, "edge", "paced"), args.refactor / f"{suite}-edge-paced"],
                suite,
            )
            for suite in ("pilot", "long5")
        }
    if args.edge_untraced:
        report["edge_untraced_pilot"] = summarize_run(
            args.edge_untraced / "pilot-edge-paced", "pilot"
        )[0]
    write_json(args.output, report)


if __name__ == "__main__":
    main()
