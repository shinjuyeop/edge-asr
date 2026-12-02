"""Compute matched actual-paced caption latency and audio-domain parity."""

import argparse
import json
from itertools import zip_longest
from pathlib import Path

from edge_asr.artifacts import iter_jsonl, read_jsonl
from edge_asr.metrics import distribution
from edge_asr.tools.reports import stream_parity
from edge_asr.viewer.boundary_errors import paired_word_display, word_display_delays
from edge_asr.viewer.continuity import continuity
from edge_asr.viewer.onsets import annotated_words
from experiments.zipformer_b5_1.summarize import summarize
from experiments.zipformer_b5_2 import compare as scoring
from experiments.zipformer_b6b.report import profile, replay
from experiments.zipformer_b10a.report import E0, captions, read
from experiments.zipformer_b10b.report import residency


def timing(values):
    return distribution(values, include_p99=True)


def normalize_events(path, ignored_fields):
    return ({k: v for k, v in row.items() if k not in ignored_fields} for row in iter_jsonl(path))


def validate_supply(paths, worker):
    excluded = {"start_frame", "end_frame"}
    raw = stream_parity.compare(paths, pacing_modes=("realtime", "realtime"))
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
    native = (normalize_events(path / "native-tokens.jsonl", excluded) for path in paths)
    deltas = [
        (b["end_frame"] - a["end_frame"]) / worker["audio"]["sample_rate_hz"]
        for a, b in zip_longest(*(iter_jsonl(p / "native-tokens.jsonl") for p in paths))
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
    worker = read(path / "worker.json")
    stats, raw, _ = replay(path, worker, gains, None)
    stats.pop("boundaries", None)
    tel = worker["telemetry"]
    stats.update(
        input_chunk_ms=worker["input_chunk_ms"],
        decode_per_s=worker["partial_scheduler"]["decode_steps"] / worker["audio"]["duration_s"],
        chunks_processed=tel["processed_chunks"],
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


def shorter(root, gains, annotation):
    rows = {}
    for path in sorted(root.iterdir()):
        if not (path / "worker.json").is_file():
            continue
        receipt = read(path / "worker.json")
        if receipt["status"] != "completed":
            rows[path.name] = {
                "status": receipt["status"],
                "error": receipt.get("error"),
            }
            continue
        label = path.name.split("-")[0]
        # Natural and paired probe records have the same single authoritative word annotation.
        worker, row, _, _ = view(path, gains, annotation if label == "paired" else None)
        rows[path.name] = {
            **row,
            "quality": [
                {k: r[k] for k in ("id", "score", "ambiguous")}
                for r in summarize(path, gains, worker=worker)["rows"]
            ],
        }
    for suite in ("smoke", "pilot", "paired", "endpoint", "onset", "silence", "low-volume"):
        base = root / f"{suite}-fast-100-stock"
        candidate = root / f"{suite}-fast-100-n160"
        if all(rows.get(p.name, {}).get("pipeline_complete") for p in (base, candidate)):
            reference, new = [
                scoring.compact(p, scoring.load_worker(p), gains, summarize)
                for p in (base, candidate)
            ]
            rows[candidate.name]["quality_delta_vs_stock"] = scoring.compare(reference, new)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--models", type=Path)
    args = parser.parse_args()
    gains = {r["id"]: r["gain_db"] for r in read_jsonl(E0 / "low-volume.jsonl")}
    annotation = E0 / "natural-extra.jsonl"
    reports = {
        p.parent.name: {
            **profile(p.parent),
            "first_decode_input_pcm_s": next(
                row["pcm_end"] / 16000
                for row in iter_jsonl(p.parent / "steps.jsonl")
                if row.get("decode_calls")
            ),
        }
        for p in sorted(args.archive.glob("*/profile.json"))
    }
    result = {
        "schema_version": 1,
        "screen": screen(args.archive, gains, annotation),
        "profiles": reports,
    }
    if args.native:
        result["native"] = shorter(args.native, gains, annotation)
    if args.models:
        result["models"] = read(args.models)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
