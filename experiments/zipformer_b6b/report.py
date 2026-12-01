"""회수한 B6-B 프로파일과 기존 자막·문두 평가를 JSON으로 묶는다."""

import argparse
import json
import re
from pathlib import Path

from edge_asr.artifacts import digest, read_jsonl
from edge_asr.metrics import distribution
from edge_asr.qwen.viewer.boundary_errors import (
    boundary_errors,
    cut_words,
    paired_windows,
    paired_word_display,
    word_display_delays,
)
from edge_asr.qwen.viewer.continuity import continuity
from edge_asr.qwen.viewer.onsets import annotated_words
from edge_asr.tools.reports import stream_parity
from experiments.zipformer_b5_1.summarize import summarize
from experiments.zipformer_b5_2 import compare as b5


def read(path):
    return json.loads(path.read_text())


def latency(values):
    return distribution(values, include_p99=True)


def thermal(path, start, duration):
    rows = read_jsonl(path / "thermal.jsonl")
    live = [r for r in rows if start <= r["monotonic_s"] <= start + duration]
    temperatures = [r["temperature_mc"] / 1000 for r in live if r["temperature_mc"] is not None]
    clocks = [r["arm_clock_hz"] / 1e6 for r in live if r.get("arm_clock_hz")]
    return {
        "sample_count": len(live),
        "temperature_c": latency(temperatures),
        "clock_mhz": latency(clocks),
        "minimum_clock_mhz": min(clocks) if clocks else None,
        "whole_guard_max_c": max(r["temperature_mc"] for r in rows) / 1000 if rows else None,
        "stream_current_limit_samples": sum(bool(r["current_limits"]) for r in live),
        "guard_current_limit_samples": sum(bool(r["current_limits"]) for r in rows),
        "governors": sorted({r["governor"] for r in live}),
    }


def profile(path):
    data = read(path / "profile.json")
    guard = read(path / "execution.json")
    if data["status"] != "completed" or guard["status"] != "completed":
        raise ValueError(f"완료 프로파일이 필요합니다. {path}")
    steps = read_jsonl(path / "steps.jsonl")
    cuts = [r for r in steps if r["phase"] == "input"]
    decoded = [r for r in cuts if r.get("decode_calls")]
    roles = ("encoder", "predictor", "joiner")
    fields = (*roles, "before_encoder", "after_last_ort")
    duration = data["frames"] / 16000
    elapsed = data["telemetry"]["replay_elapsed_s"]
    return {
        "status": data["status"],
        "source_commit": data["source_commit"],
        "warmup_pcm_sha256": data["warmup_pcm_sha256"],
        "pcm_sha256": data["pcm_sha256"],
        "model_sha256": data["model_sha256"],
        "profile_sha256": digest(path / "profile.json"),
        "steps_sha256": digest(path / "steps.jsonl"),
        "audio_s": duration,
        "unpaced_s": elapsed,
        "rtf": elapsed / duration,
        "decode_ms": latency([r["decode_ns"] / 1e6 for r in decoded]),
        "input_chunk_ms": latency([r["python_and_native_ns"] / 1e6 for r in cuts]),
        "all_audio_stage_ms": {
            key: sum(r.get(key + "_ns", 0) for r in steps) / 1e6
            for key in ("decode", "feed", "read_text", "publish", *fields)
            if any(key + "_ns" in r for r in steps)
        },
        "ort_roles_ms": {
            role: latency([r[role + "_ns"] / 1e6 for r in decoded if role + "_ns" in r])
            for role in fields
        },
        "replay_cpu_s": data["resources"]["process_cpu_s"],
        "rss_before_after_mib": [data[key]["rss_mib"] for key in ("before", "after")],
        "rss_max_mib": data["resources"]["resources"]["rss_observed_max_mib"],
        "final_count": len(data["segments"]),
        "hypothesis": data["hypothesis"],
        "telemetry": data["telemetry"],
        "thermal": thermal(path, data["telemetry"]["t0_monotonic_ns"] / 1e9, elapsed),
    }


def replay(path, worker, gains, annotation):
    raw = b5.compact(path, worker, gains, summarize)
    elapsed = worker["telemetry"]["replay_elapsed_s"]
    pace = raw["pacing"]
    retained = (
        "source_commit pcm_sha256 model_sha256 config_sha256 warmup_input input_chunk_ms "
        "track_score gain_buckets stability source_count ambiguous_finals false_finals "
        "false_visible_sources empty_endpoints dropped_chunks failed_calls final_count segment_count "
        "decode_step_s pacing first_body_s source_end_to_final_s process_cpu_s cpu_pct_4core rss_mib "
        "worker_sha256 jobs_sha256 source_manifest_sha256"
    ).split()
    stats = {key: raw[key] for key in retained}
    times = worker["replay_resources"]["resources"].get("rss_samples", [])
    stats.update(
        cpu_policy={
            "num_threads": raw["config"]["num_threads"],
            "blank_penalty": raw["config"].get("blank_penalty", 0),
            "provider_config": raw["config"].get("cpu_provider_config"),
        },
        audio_s=worker["audio"]["duration_s"],
        elapsed_s=elapsed,
        rtf=elapsed / worker["audio"]["duration_s"] if pace == "unpaced" else None,
        decode_ms={
            key: value if key == "n" or value is None else value * 1000
            for key, value in raw["decode_step_s"].items()
        },
        chunk_ms=latency(
            [v * 1000 for v in worker["telemetry"].get("chunk_processing_s_values", [])]
        ),
        rss_first_last_mib=[times[0]["rss_mib"], times[-1]["rss_mib"]] if times else None,
        thermal=thermal(path, worker["telemetry"]["t0_monotonic_ns"] / 1e9, elapsed),
    )
    if pace == "realtime":
        events = read_jsonl(path / "jobs.jsonl")
        words = annotated_words(annotation, worker["sources"], 16000) if annotation else {}
        captions = continuity(worker, events, speech_words=words)
        stats["caption_metrics"] = {
            key: captions[key]
            for key in ("annotated_speech_fresh_gaps", "meaningful_fresh_gap_s")
            if key in captions
        }
        stats["boundaries"] = worker["segments"]
        if words:
            stats["cut_annotated_words"] = cut_words(words, worker["segments"])
        return stats, raw, word_display_delays(words, events, 16000) if words else None
    return stats, raw, None


def comparison(paths, workers, evidence, *, clock_change, penalty_change):
    first, second = paths
    before, after = evidence[first][1], evidence[second][1]
    old, new = workers[first], workers[second]
    excluded = {"cpu_provider_config"}
    weights = [
        {k: v for k, v in x["model_sha256"].items() if k not in excluded} for x in (before, after)
    ]
    model = [
        {
            k: v
            for k, v in x["config"].items()
            if k not in excluded | {"num_threads", "blank_penalty"}
        }
        for x in (before, after)
    ]
    if weights[0] != weights[1] or model[0] != model[1]:
        raise ValueError(f"가중치 또는 고정 모델 설정 불일치: {first.name} / {second.name}")
    caps = [int(re.search(r"-(1500000|2400000)-p", p.name)[1]) for p in paths]
    if clock_change != (caps[0] != caps[1]):
        raise ValueError(f"CPU 상한과 비교 의도가 다릅니다. {first.name} / {second.name}")
    blank_changed = before["config"].get("blank_penalty", 0) != after["config"].get(
        "blank_penalty", 0
    )
    if penalty_change != blank_changed:
        raise ValueError(f"탐색 설정과 비교 의도가 다릅니다. {first.name} / {second.name}")
    proof = stream_parity.compare(paths)
    omit = {"config", "model_files", "source_commit"}
    if old["input_pacing"] == new["input_pacing"]:
        omit.add("pacing_modes")
    identities = (
        "audio",
        "sources",
        "input_manifest_sha256",
        "input_chunk_ms",
        "warmup_input",
        "runtime",
        "settings",
        "finished",
    )
    if not all(proof["checks"][key] for key in identities):
        raise ValueError(f"PCM·워밍업·실행 정책 불일치: {first.name} / {second.name}")
    quality = b5.compare(before, after)
    quality["changed"] = [
        {k: v for k, v in row.items() if k not in ("hypothesis", "reference")}
        for row in quality["changed"]
    ]
    result = {
        "runs": [p.name for p in paths],
        "cpu_caps_khz": caps,
        "clock_change": clock_change,
        "penalty_change": penalty_change,
        "output_checks": proof["checks"],
        "strict_stream_parity": proof["equivalent"],
        "identical_output": all(v for k, v in proof["checks"].items() if k not in omit)
        and proof["native_tokens"] is True,
        "native_tokens_equal": proof["native_tokens"],
        "events": proof["events"],
        "quality": quality,
        "caption_comparison": None,
    }
    if quality["both_realtime"]:
        word_values = [evidence[p][2] for p in paths]
        boundaries = [boundary_errors(w) for w in (old, new)]
        result["caption_comparison"] = {
            "common_word_delay": paired_word_display(*word_values) if all(word_values) else None,
            "boundary": paired_windows(old, new, *boundaries),
            "inserted_boundary_copies": [b["inserted_copies"] for b in boundaries],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--low-volume", type=Path, required=True)
    args = parser.parse_args()
    plan = read(args.plan)
    gains = {r["id"]: r["gain_db"] for r in read_jsonl(args.low_volume)}
    workers, evidence, tests = {}, {}, {}
    for name, pair in plan["pairs"].items():
        paths = [args.raw / key for key in pair["runs"]]
        for path in paths:
            if path in workers:
                continue
            annotation = plan["annotations"].get(path.name.split("-b0-")[0])
            workers[path] = read(path / "worker.json")
            evidence[path] = replay(
                path, workers[path], gains, Path(annotation) if annotation else None
            )
        tests[name] = comparison(
            paths,
            workers,
            evidence,
            clock_change=pair.get("clock_change", False),
            penalty_change=pair.get("penalty_change", False),
        )
    profiles = {
        p.parent.name: profile(p.parent)
        for p in sorted(args.raw.glob("profile-*/profile.json"))
        if read(p)["status"] == "completed"
    }
    doc = {
        "schema_version": 1,
        "profiles": profiles,
        "runs": {p.name: entry[0] for p, entry in evidence.items()},
        "comparisons": tests,
    }
    print(json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
