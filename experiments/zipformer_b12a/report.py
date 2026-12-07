"""Compute matched actual-paced caption latency and audio-domain parity."""

import argparse
import json
from collections import Counter
from itertools import zip_longest
from pathlib import Path

from edge_asr.artifacts import digest, iter_jsonl, read_json, read_jsonl
from edge_asr.metrics import distribution
from edge_asr.tools.reports import stream_parity
from edge_asr.viewer.boundary_errors import paired_word_display, word_display_delays
from edge_asr.viewer.continuity import continuity
from edge_asr.viewer.onsets import annotated_words
from experiments.zipformer_b5_1.summarize import summarize
from experiments.zipformer_b5_2 import compare as scoring
from experiments.zipformer_b6b.report import profile, replay
from experiments.zipformer_b10a.report import E0, captions
from experiments.zipformer_b10b.report import residency


def timing(values):
    return distribution(values, include_p99=True)


def system_core_usage(path, start_s, end_s):
    samples = [
        row["system_cpu_ticks"]
        for row in iter_jsonl(path)
        if start_s <= row["monotonic_s"] <= end_s and "system_cpu_ticks" in row
    ]
    if len(samples) < 2:
        return None
    utilization = {}
    for cpu, last in samples[-1].items():
        delta = [b - a for a, b in zip(samples[0][cpu], last, strict=True)]
        utilization[cpu] = 100 * (sum(delta) - delta[3] - delta[4]) / sum(delta)
    return {"scope": "system_busy_not_process_attribution", "busy_percent": utilization}


def normalize_events(path, ignored_fields):
    return ({k: v for k, v in row.items() if k not in ignored_fields} for row in iter_jsonl(path))


def native_coordinates(path):
    reasons = Counter()
    max_grid_error_s = 0.0
    unordered = 0
    max_trace_end = 0
    for row in iter_jsonl(path):
        reasons[row["reason"]] += 1
        timestamps = row["timestamps"]
        for value in (row["start_time"], *timestamps):
            max_grid_error_s = max(max_grid_error_s, abs(value - 0.04 * round(value / 0.04)))
        unordered += any(b < a for a, b in zip(timestamps, timestamps[1:]))
        max_trace_end = max(max_trace_end, row["end_frame"])
    return {
        "sha256": digest(path),
        "reason_counts": reasons,
        "timestamp_grid_s": 0.04,
        "max_timestamp_grid_error_s": max_grid_error_s,
        "events_with_decreasing_token_timestamps": unordered,
        "last_pcm_bucket_end_frame": max_trace_end,
    }


def validate_supply(paths, worker, *, pacing="realtime"):
    excluded = {"start_frame", "end_frame"}
    raw = stream_parity.compare(paths, pacing_modes=(pacing, pacing))
    comparable = (
        "pacing_modes",
        "audio",
        "sources",
        "input_manifest_sha256",
        "warmup_input",
        "runtime",
        "model_files",
        "finished",
    )
    if not all(raw["checks"][name] for name in comparable):
        raise ValueError(f"Unmatched supply comparison: {paths}")
    traces = [path / "native-tokens.jsonl" for path in paths]
    if not all(path.is_file() for path in traces):
        return {**raw, "same_native_token_events_ignoring_pcm_bucket_bounds": None}
    native = (normalize_events(path, excluded) for path in traces)
    deltas = [
        (b["end_frame"] - a["end_frame"]) / worker["audio"]["sample_rate_hz"]
        for a, b in zip_longest(*(iter_jsonl(p) for p in traces))
        if a and b and a["reason"] == b["reason"] and a["segment_id"] == b["segment_id"]
    ]
    return {
        **raw,
        "same_native_token_events_ignoring_pcm_bucket_bounds": all(
            a == b for a, b in zip_longest(*native)
        ),
        "pcm_bucket_end_delta_s": timing(deltas),
        "max_abs_pcm_bucket_end_delta_ms": max(map(abs, deltas), default=0) * 1000,
    }


def view(path, gains, annotation):
    worker = read_json(path / "worker.json")
    stats, raw, _ = replay(path, worker, gains, None)
    stats.pop("boundaries", None)
    tel = worker["telemetry"]
    stats.update(
        input_chunk_ms=worker["input_chunk_ms"],
        decode_per_s=worker["partial_scheduler"]["decode_steps"] / worker["audio"]["duration_s"],
        chunks_processed=tel["processed_chunks"],
        pcm_producer_cpu_s=tel.get("producer_cpu_s"),
        capture_lag_s=timing(tel.get("capture_lag_s_values", [])),
        queue_wait_s=timing(tel.get("queue_wait_s_values", [])),
        backlog_max_audio_s=tel.get("backlog", {}).get("event_max_audio_s"),
        backlog_max_oldest_wait_s=tel.get("backlog", {}).get("event_max_oldest_wait_s"),
        backlog_end_audio_s=tel.get("backlog", {}).get("end_audio_s"),
        pipeline_complete=worker["pipeline"]["complete"],
    )
    words = None
    if worker["input_pacing"] == "realtime":
        events = read_jsonl(path / "jobs.jsonl")
        if (path / "captions.jsonl").is_file():
            stats["display"] = captions(path, worker)
            stats["display_log_bytes"] = (path / "captions.jsonl").stat().st_size
        rate = worker["audio"]["sample_rate_hz"]
        labels = annotated_words(annotation, worker["sources"], rate) if annotation else {}
        stages = continuity(
            worker, events, speech_words=labels, word_starts={k: v[0][0] for k, v in labels.items()}
        )
        stats["first_four_s"] = stages["meaningful_four_s"]
        stats["speech_fresh_gaps"] = stages["annotated_speech_fresh_gaps"]
        stats["first_from_speech_onset"] = stages["onsets"]["seconds"]["word_to_first"]
        if labels:
            words = word_display_delays(labels, events, rate)
            stats["word_latency"] = {
                **{k: v for k, v in words.items() if k != "observations"},
                "first_visible_word_end_delay_s": timing(
                    [x["delay_s"] for x in words["observations"]]
                ),
            }
        pss = path.parent / f"{path.name}.pss.jsonl"
        if pss.is_file():
            stats["memory"] = residency(pss, worker)
            start = tel["t0_monotonic_ns"] / 1e9
            stats["system_core_usage"] = system_core_usage(pss, start, start + stats["elapsed_s"])
    return worker, stats, raw, words


def screen(root, gains, annotation):
    result = {}
    for repeat in ("a", "b"):
        paths = {ms: root / f"paired-paced-{ms}-{repeat}" for ms in (100, 80, 40, 20)}
        data = {ms: view(path, gains, annotation) for ms, path in paths.items()}
        baseline = data[100]
        result[repeat] = {
            str(ms): {
                **row,
                "same_day_words": paired_word_display(baseline[3], words),
                "parity": validate_supply((paths[100], paths[ms]), worker),
            }
            for ms, (worker, row, _, words) in data.items()
        }
    return result


def quality_deltas(root, rows, gains):
    contrasts = {
        "smoke": ("r320fp", "r320i8", "n160"),
        "pilot": ("r320fp", "r320i8", "n160"),
        **dict.fromkeys(("endpoint", "onset", "silence", "low-volume"), ("n160", "feed20")),
    }
    for suite, variants in contrasts.items():
        base = root / f"{suite}-fast-100-stock"
        if not rows.get(base.name, {}).get("pipeline_complete"):
            continue
        original = scoring.load_worker(base)
        reference = scoring.compact(base, original, gains, summarize)
        for variant in variants:
            period = 20 if variant == "feed20" else 100
            candidate = root / f"{suite}-fast-{period}-{variant}"
            if not rows.get(candidate.name, {}).get("pipeline_complete"):
                continue
            worker = scoring.load_worker(candidate)
            for key in ("sources", "audio", "input_pacing", "input_manifest_sha256"):
                if worker[key] != original[key]:
                    raise ValueError(f"Unmatched quality run {candidate.name}: {key}")
            new = scoring.compact(candidate, worker, gains, summarize)
            rows[candidate.name]["quality_delta_vs_stock"] = scoring.compare(reference, new)


def shorter(root, gains, annotation):
    rows = {}
    word_pairs = {}
    for path in sorted(root.iterdir()):
        if not (path / "worker.json").is_file():
            continue
        receipt = read_json(path / "worker.json")
        if receipt["status"] != "completed":
            rows[path.name] = {
                "status": receipt["status"],
                "error": receipt.get("error"),
            }
            continue
        label = path.name.split("-")[0]
        # Natural and paired probe records have the same single authoritative word annotation.
        worker, row, _, words = view(path, gains, annotation if label == "paired" else None)
        if words:
            word_pairs[path.name] = worker, words
        rows[path.name] = {
            **row,
            "native_coordinates": native_coordinates(path / "native-tokens.jsonl"),
            "quality": [
                {k: r[k] for k in ("id", "score", "ambiguous")}
                for r in summarize(path, gains, worker=worker)["rows"]
            ],
        }
    quality_deltas(root, rows, gains)
    control = word_pairs.get("paired-paced-100-stock")
    if control:
        for name, (worker, words) in word_pairs.items():
            for key in ("sources", "audio", "input_pacing", "input_manifest_sha256"):
                if worker[key] != control[0][key]:
                    raise ValueError(f"Unmatched paired run {name}: {key}")
            rows[name]["same_day_words"] = paired_word_display(control[1], words)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--profile-archive", type=Path)
    parser.add_argument("--sustained", type=Path)
    parser.add_argument("--plain-profile-archive", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--decoder-check", type=Path)
    args = parser.parse_args()
    gains = {r["id"]: r["gain_db"] for r in read_jsonl(E0 / "low-volume.jsonl")}
    annotation = E0 / "natural-extra.jsonl"
    roots = [
        x
        for x in (
            args.archive,
            args.profile_archive,
            args.native,
            args.sustained,
            args.plain_profile_archive,
        )
        if x is not None
    ]
    reports = {
        p.parent.name: profile_timings(p.parent)
        for root in roots
        for p in sorted(root.glob("*/profile.json"))
    }
    result = {
        "schema_version": 1,
        "screen": screen(args.archive, gains, annotation),
        "profiles": reports,
        "raw_archives": [
            {
                "id": root.parent.name,
                "sha256_manifest": digest(root.parent / "rp5-SHA256SUMS"),
                "verified_files": len(
                    (root.parent / "rp5-SHA256-verified.log").read_text().splitlines()
                ),
            }
            for root in roots
            if (root.parent / "rp5-SHA256-verified.log").exists()
        ],
    }
    if args.native:
        result["native"] = shorter(args.native, gains, annotation)
    if args.native and args.plain_profile_archive:
        result["feed80_regression"] = {}
        for suite in ("smoke", "endpoint"):
            control = args.native / f"{suite}-fast-100-stock"
            feed80 = args.plain_profile_archive / f"{suite}-fast-80-feed80"
            worker, stats, _, _ = view(feed80, gains, None)
            result["feed80_regression"][suite] = {
                **stats,
                "parity": validate_supply((control, feed80), worker, pacing="unpaced"),
            }
    if args.sustained:
        paths = [args.sustained / f"stress-paced-{ms}-supply" for ms in (100, 80)]
        result["sustained"] = {}
        for ms, path in zip((100, 80), paths, strict=True):
            worker, stats, raw, _ = view(path, gains, None)
            guard = read_json(path / "execution.json")
            result["sustained"][str(ms)] = {
                **stats,
                "before_temperature_c": guard["before"]["temperature_mc"] / 1000,
                "trace_native": bool(worker["settings"].get("trace_native")),
                "sources": [
                    {
                        "id": row["id"],
                        "first_text_s": row["first_text_s"],
                        "final_present": bool(row["hypothesis"]),
                        "ambiguous": row["ambiguous"],
                        "score": row["score"],
                    }
                    for row in raw["rows"]
                ],
            }
        result["sustained"]["parity"] = validate_supply(paths, read_json(paths[0] / "worker.json"))
    if args.models:
        result["models"] = read_json(args.models)
    if args.decoder_check:
        result["predictor_embedding"] = read_json(args.decoder_check)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


def profile_timings(path):
    steps = list(iter_jsonl(path / "steps.jsonl"))
    detail = profile(path)
    for key in ("encoder", "predictor", "joiner", "before_encoder", "after_last_ort"):
        detail["ort_roles_ms"][key] = timing(
            [r[key + "_ns"] / 1e6 for r in steps if r["phase"] == "input" and key + "_ns" in r]
        )
    detail["first_decode_input_pcm_s"] = next(
        row["pcm_end"] / 16000 for row in steps if row.get("decode_calls")
    )
    return detail


if __name__ == "__main__":
    main()
