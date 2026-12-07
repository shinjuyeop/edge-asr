"""실측한 캐시, 자막 표시, 장문 PSS와 MatMul 기록을 대조한다."""

import argparse
import bisect
import csv
import json
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

from edge_asr.artifacts import digest, read_json, read_jsonl
from edge_asr.captions.incremental import skeleton
from edge_asr.captions.sidecar import CaptionSidecar, iter_caption_events
from edge_asr.metrics import distribution
from edge_asr.tools.reports.stream_parity import compare
from edge_asr.viewer.analysis import source_metrics
from edge_asr.viewer.continuity import continuity
from experiments.zipformer_b6b.report import profile, thermal
from experiments.zipformer_b10a.report import E0, captions, pair

CACHE_FIELDS = ("wall", "cpu", "allocations", "allocation_ns", "bytes", "copies", "copy_ns")
CACHE_COLUMNS = (
    "begin_ns",
    "total_ns",
    *(f"{phase}_{field}" for phase in ("stack", "unstack") for field in CACHE_FIELDS),
    "encoder_ns",
    "ort_ns",
    "input_release_ns",
    "tail_release_ns",
)


def residency(path, worker):
    origin = worker["telemetry"]["t0_monotonic_ns"] / 1e9
    duration = worker["telemetry"]["replay_elapsed_s"]
    rows = [{**row, "at_s": row["monotonic_s"] - origin} for row in read_jsonl(path)]
    points = [row for row in rows if 0 <= row["at_s"] <= duration]
    preparing = [row for row in rows if row["at_s"] < 0]
    memory_fields = ("Rss_kib", "Pss_kib", "Pss_Anon_kib", "Pss_File_kib", "Private_Dirty_kib")
    if not points:
        raise ValueError(f"해당 입력 구간의 PSS 표본이 없습니다. {path}")
    windows = {}
    for start in range(0, int(duration) + 1, 300):
        samples = [row for row in points if start <= row["at_s"] < start + 300]
        windows[start] = {
            key: distribution([row[key] / 1024 for row in samples if key in row])
            for key in memory_fields
        }
    return {
        "sha256": digest(path),
        "scope": "worker_smaps_rollup_external_10s",
        "before_input": preparing[-1] if preparing else None,
        "first": points[0],
        "last": points[-1],
        "peak_mib": {
            key: max((row[key] / 1024 for row in points if key in row), default=None)
            for key in memory_fields
        },
        "five_minute_mib": windows,
    }


def display_wait(run):
    output = run / "captions.jsonl"
    if not output.exists():
        return None
    events = read_jsonl(run / "jobs.jsonl")
    styled = defaultdict(list)
    raw = defaultdict(list)
    boundaries = Counter()
    for row in events:
        if row["type"] == "segment_end":
            boundaries["empty_endpoint"] += 1
        if row["type"] != "result":
            continue
        if row.get("kind") == "final":
            boundaries["final"] += 1
        if row.get("kind") == "partial":
            raw[row["segment_id"]].append(row)
            if not row.get("hypothesis", "").strip():
                boundaries["empty_partial"] += 1
    for row in iter_caption_events(output):
        if row.get("kind") in ("partial", "final"):
            styled[row["segment_id"]].append(
                (row["published_s"], skeleton(row["hypothesis"]), row["job_id"], row["kind"])
            )
    wait, refresh = [], []
    no_matching, later_raw, length = 0, 0, 0
    for segment, series in raw.items():
        entries = styled[segment]
        times = [row[0] for row in entries]
        end_by_job = {
            event["job_id"]: following["published_s"]
            for event, following in zip(series, series[1:])
        }
        later_raw += sum(
            end_by_job.get(job, float("inf")) < at
            for at, _, job, kind in entries
            if kind == "partial"
        )
        partial_times = [at for at, _, _, kind in entries if kind == "partial"]
        refresh += [b - a for a, b in zip(partial_times, partial_times[1:])]
        previous = None
        for row in series:
            text = skeleton(row.get("hypothesis") or "")
            if text == previous or not text:
                previous = text
                continue
            previous = text
            length += 1
            start = row["published_s"]
            index = bisect.bisect_left(times, start)
            for at, content, _, _ in islice(entries, index, None):
                if content.startswith(text):
                    wait.append(at - start)
                    break
            else:
                no_matching += 1
    return {
        "scope": "raw_new_body_through_first_formatted_partial_or_final_with_identical_body_prefix",
        "wait_s": distribution(wait, include_p99=True),
        "refresh_gap_s": distribution(refresh, include_p99=True),
        "raw_changed_nonempty": length,
        "unmatched": no_matching,
        "stored_format_after_newer_raw": later_raw,
        "endpoints": dict(boundaries),
    }


def native_trace(path, run):
    worker = read_json(run / "profile.json")
    origin = worker["telemetry"]["t0_monotonic_ns"]
    samples = []
    with path.open() as file:
        for values in csv.reader(file):
            if len(values) != len(CACHE_COLUMNS):
                raise ValueError(f"캐시 계측 열 수를 확인하세요. {path}")
            row = dict(zip(CACHE_COLUMNS, map(int, values), strict=True))
            if row["begin_ns"] >= origin:
                samples.append(row)
    result = {}
    for field in CACHE_COLUMNS[1:]:
        count_or_bytes = field.endswith(("allocations", "copies", "bytes"))
        result[field] = distribution(
            [row[field] if count_or_bytes else row[field] / 1e6 for row in samples],
            include_p99=True,
        )
    return {"sha256": digest(path), "units": "counts, bytes, or milliseconds", "fields": result}


def audit_compaction(path):
    encoder, decoder = CaptionSidecar(), CaptionSidecar()
    count, encoded_bytes = 0, 0
    for row in iter_caption_events(path):
        compact = encoder.encode(row)
        if decoder.decode(compact) != row:
            raise ValueError(f"접두부 복원 후 발행 기록이 다릅니다. {path}, {row['job_id']}")
        count += "prefix_job_id" in compact
        encoded_bytes += len(json.dumps(compact, ensure_ascii=False).encode()) + 1
    return {
        "scope": "host_offline_exact_roundtrip_of_archived_display_events",
        "full_bytes": path.stat().st_size,
        "compact_bytes": encoded_bytes,
        "referenced_rows": count,
    }


def heap_probe(root):
    path = root / "short/heap.jsonl"
    worker = root / "long5-fast-heap-probe/worker.json"
    if not path.is_file() or not worker.is_file():
        return None
    receipt = read_json(worker)
    origin = receipt.get("telemetry", {}).get("t0_monotonic_ns")
    if receipt["status"] != "completed" or not origin:
        return {"status": receipt["status"], "sha256": digest(path)}
    rows = read_jsonl(path)
    start = origin / 1e9
    end = start + receipt["telemetry"]["replay_elapsed_s"]
    live = [row for row in rows if start <= row["monotonic_s"] <= end]
    return {
        "scope": "lab_no_caption_tracemalloc_and_glibc_overlapping_allocations",
        "sha256": digest(path),
        "status": receipt["status"],
        "audio_s": receipt["audio"]["duration_s"],
        "samples": len(rows),
        "process_start": rows[0],
        "first_during_input": live[0] if live else None,
        "last_during_input": live[-1] if live else None,
        "before_process_exit": rows[-1],
        "replay_rss_mib": receipt["replay_resources"]["resources"]["rss_observed_max_mib"],
    }


def long_arm(run, worker):
    stats = worker["telemetry"]
    samples = worker["replay_resources"]
    scheduler = worker["partial_scheduler"]
    raw = read_jsonl(run / "jobs.jsonl")
    source = source_metrics(worker["sources"], raw)["rows"]
    gaps = continuity(worker, raw)["meaningful_fresh_gap_s"]
    resume = worker["sources"][1]["start"]
    silence_end_s = resume / worker["audio"]["sample_rate_hz"] + 12
    after_silence = next(
        (
            event["published_s"] - silence_end_s
            for event in raw
            if event["type"] == "result"
            and event.get("displayed")
            and event["published_s"] >= silence_end_s
            and event["end_frame"] > resume
        ),
        None,
    )
    elapsed = stats["replay_elapsed_s"]
    return {
        "run": run.name,
        "source_commit": worker["source_commit"],
        "audio": worker["audio"],
        "mode": worker["input_pacing"],
        "config_sha256": worker["config_sha256"],
        "model_sha256": {key: v["sha256"] for key, v in worker["model_files"].items()},
        "track_score": {
            k: v
            for k, v in worker["final_transcript_score"].items()
            if not k.startswith("normalized_")
        },
        "processed_chunks": stats["processed_chunks"],
        "dropped_chunks": stats["dropped_chunks"],
        "failed_calls": worker["failed_calls"],
        "final_count": worker["final_count"],
        "segment_count": len(worker["segments"]),
        "first_body_s": distribution(
            [row["first_s"] for row in source if row["first_s"] is not None]
        ),
        "source_end_to_final_s": distribution(
            [row["file_end_s"] for row in source if row["file_end_s"] is not None]
        ),
        "resume_first_body_s": after_silence,
        "fresh_gap_s": gaps,
        "decode_ms": {
            key: value if key == "n" or value is None else value * 1000
            for key, value in scheduler["decode_step_s"].items()
        },
        "process_cpu_s": samples["process_cpu_s"],
        "cpu_pct_4core": samples["process_cpu_s"] / samples["elapsed_s"] * 25,
        "producer_cpu_s": stats.get("producer_cpu_s"),
        "rss_mib": samples["resources"]["rss_observed_max_mib"],
        "thermal": thermal(run, stats["t0_monotonic_ns"] / 1e9, elapsed),
        "raw_jobs_bytes": (run / "jobs.jsonl").stat().st_size,
        "display_log_bytes": (run / "captions.jsonl").stat().st_size,
        "display": captions(run, worker),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rp5", type=Path)
    p.add_argument("--host", type=Path)
    p.add_argument("--expanded", type=Path)
    p.add_argument("--sustained-only", action="store_true")
    args = p.parse_args()
    root = args.rp5
    gains = {row["id"]: row["gain_db"] for row in read_jsonl(E0 / "low-volume.jsonl")}
    sustained = [root / f"stress-paced-{policy}" for policy in ("s0", "s1")]
    sustained_workers = [read_json(run / "worker.json") for run in sustained]
    proof = compare(sustained, pacing_modes=("realtime", "realtime"))
    if not proof["equivalent"] or proof["native_tokens"] is not True:
        raise ValueError(f"지속 입력의 대조 조건 또는 원전사·토큰 불일치. {proof}")
    result = {
        "schema_version": 1,
        "sustained": {
            "parity": proof,
            "runs": [
                long_arm(run, worker)
                for run, worker in zip(sustained, sustained_workers, strict=True)
            ],
        },
        "admission": (root / "sustained/admission.txt").read_text().splitlines(),
        "caption_compaction": audit_compaction(sustained[1] / "captions.jsonl"),
    }
    for policy, run, arm, worker in zip(
        ("s0", "s1"), sustained, result["sustained"]["runs"], sustained_workers, strict=True
    ):
        arm["decode_5min_s"] = worker["partial_scheduler"]["decode_5min_s"]
        arm["memory"] = residency(root / f"sustained/{policy}-pss.jsonl", worker)
        arm["display_wait"] = display_wait(run)
        arm["output_complete"] = arm["final_count"] == arm["segment_count"]
        arm["console_bytes"] = (run / "console.log").stat().st_size
        arm["token_trace_bytes"] = (run / "native-tokens.jsonl").stat().st_size
    if args.sustained_only:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    raw_pairs = {
        "official_clone_smoke": ("smoke-fast-official", "smoke-fast-clone"),
        "cache_smoke": ("smoke-fast-clone", "smoke-fast-move"),
        "cache_pilot": ("pilot-fast-clone", "pilot-fast-move"),
        "cache_endpoint": ("endpoint-fast-clone", "endpoint-fast-move"),
        "cache_paced": ("paired-paced-clone", "paired-paced-move"),
        "sidecar_paced": ("long1-paced-full-display-log", "long1-paced-compact-display-log"),
    }
    result["pairs"] = {
        name: pair(
            [root / key for key in ids],
            gains,
            annotation=E0 / "natural-extra.jsonl" if name == "cache_paced" else None,
        )
        for name, ids in raw_pairs.items()
        if all((root / key / "worker.json").exists() for key in ids)
    }
    for label, values in result["pairs"].items():
        values["independent_variable"] = {
            "official_clone_smoke": "deployment_wheel_vs_rebuilt_clone",
            "sidecar_paced": "display_log_encoding",
        }.get(label, "cache_ownership")
    result["profiles"] = {
        run.name: profile(run)
        for run in root.glob("long1-profile-*")
        if (run / "profile.json").exists()
        and read_json(run / "profile.json")["status"] == "completed"
    }
    result["cache_trace"] = {
        arm: native_trace(root / f"short/{arm}-cache.csv", root / f"long1-profile-{arm}-5s-trace")
        for arm in ("clone", "move")
        if (root / f"short/{arm}-cache.csv").exists()
    }
    result["matmul"] = {path.stem: read_json(path) for path in sorted(root.glob("matmul/*.json"))}
    result["heap_probe"] = heap_probe(args.expanded or root)
    if args.expanded:
        result["expanded"] = {
            corpus: pair(
                [args.expanded / f"{corpus}-fast-{arm}" for arm in ("clone", "move")], gains
            )
            for corpus in ("cv24", "long5")
        }
        for values in result["expanded"].values():
            values["independent_variable"] = "cache_ownership"
    if args.host:
        result["saved_arm_matmul_shapes"] = read_json(args.host / "matmul-shapes.json")
        result["saved_arm_ffn_boundary"] = read_json(args.host / "b10c-ffn-boundary.json")
        result["host_studio_archive_memory"] = read_json(args.host / "studio-archive-memory.json")
        result["host_native_parity"] = compare(
            [args.host / f"smoke-{policy}-r2" for policy in ("clone", "move")],
            pacing_modes=("unpaced", "unpaced"),
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
