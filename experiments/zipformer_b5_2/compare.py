"""회수 실행의 PCM 대응·문두 회귀·자막·자원을 검산해 JSON으로 묶는다."""

import argparse
import json
import runpy
from itertools import islice
from pathlib import Path

from edge_asr.artifacts import digest, read_jsonl
from edge_asr.metrics import normalize

B5_1 = Path(__file__).resolve().parent.parent / "zipformer_b5_1" / "summarize.py"


def load_worker(run):
    worker = json.loads((run / "worker.json").read_text())
    if "input_chunk_ms" in worker and "input_pacing" in worker:
        return worker
    producer = run / "stream" / "producer.jsonl"
    with producer.open(encoding="utf-8") as log:
        first, second = (json.loads(line) for line in islice(log, 2))
    frames = first["end"] - first["start"]
    chunk_ms = round(1000 * frames / worker["audio"]["sample_rate_hz"])
    if (
        first["type"] != "enqueue"
        or second["type"] != "enqueue"
        or first["start"] != 0
        or second["start"] != first["end"]
        or second["end"] - second["start"] != frames
        or abs(second["scheduled_s"] - first["scheduled_s"] - chunk_ms / 1000) > 1e-6
        or worker["telemetry"]["replay_elapsed_s"] < worker["audio"]["duration_s"] - 0.1
    ):
        raise ValueError(f"구형 실행의 공급 범위를 확인하지 못했습니다. {run}")
    worker.update(
        input_chunk_ms=chunk_ms, input_pacing="realtime", legacy_producer_sha256=digest(producer)
    )
    return worker


def mismatch(before, after):
    differences = [
        key for key in ("audio", "sources", "input_chunk_ms") if before.get(key) != after.get(key)
    ]
    if before["settings"].get("gap_s") != after["settings"].get("gap_s"):
        differences.append("gap_s")
    models = [
        {k: v["sha256"] for k, v in worker["model_files"].items()} for worker in (before, after)
    ]
    if models[0] != models[1]:
        differences.append("model SHA-256")
    return differences


def compact(run, worker, gains, summarize):
    row = summarize(run, gains, worker=worker)
    results = read_jsonl(run / "jobs.jsonl")
    thermal = run / "thermal.jsonl"
    samples = read_jsonl(thermal) if thermal.is_file() else []
    temps = [r["temperature_mc"] for r in samples if r.get("temperature_mc") is not None]
    clocks = [r["arm_clock_hz"] for r in samples if r.get("arm_clock_hz") is not None]
    clean = [r for r in row["rows"] if r["score"] is not None]
    row.update(
        config=worker["config"]["model"],
        input_chunk_ms=worker.get("input_chunk_ms"),
        legacy_producer_sha256=worker.get("legacy_producer_sha256"),
        config_sha256=worker["config_sha256"],
        worker_sha256=digest(run / "worker.json"),
        jobs_sha256=digest(run / "jobs.jsonl"),
        source_manifest_sha256=worker.get("input_manifest_sha256"),
        warmup_input=worker.get("warmup_input"),
        model_sha256={k: v["sha256"] for k, v in worker["model_files"].items()},
        scored_sources=len(clean),
        scored_sources_errors=sum(r["score"]["errors"] for r in clean),
        scored_sources_reference_chars=sum(r["score"]["reference_characters"] for r in clean),
        false_finals=[
            r["id"]
            for r in row["rows"]
            if not normalize(r["reference"]) and normalize(r["hypothesis"]) and not r["ambiguous"]
        ],
        false_visible_sources=[
            r["id"] for r in row["rows"] if not normalize(r["reference"]) and r["first_text"]
        ],
        visible_finals=row["final_count"],
        empty_endpoints=sum(e["type"] == "segment_end" for e in results),
        endpoint_boundaries=[
            [s["owned_start_frame"], s["owned_end_frame"], s["reason"]] for s in worker["segments"]
        ],
        stability=worker.get("caption_stability"),
        rss_mib=worker["replay_resources"].get("resources", {}).get("rss_observed_max_mib"),
        max_temperature_c=max(temps) / 1000 if temps else None,
        arm_clock_samples_hz=[min(clocks), max(clocks)] if clocks else None,
        current_limit_samples=sum(bool(r.get("current_limits")) for r in samples),
    )
    return row


def compare(reference, candidate):
    pairs = zip(reference["rows"], candidate["rows"], strict=True)
    changed, attribution_changes = [], []
    for left, right in pairs:
        before, after = left["score"], right["score"]
        if left["ambiguous"] != right["ambiguous"]:
            attribution_changes.append(left["id"])
        if before is None or after is None:
            continue
        if before != after or left["hypothesis"] != right["hypothesis"]:
            changed.append(
                {
                    "id": left["id"],
                    "errors": [before["errors"], after["errors"]],
                    "leading_deletions": [before["leading_deletions"], after["leading_deletions"]],
                    "empty": [before["empty"], after["empty"]],
                    "hypothesis": [left["hypothesis"], right["hypothesis"]],
                    "reference": left["reference"],
                }
            )
    return {
        "changed": changed,
        "attribution_changes": attribution_changes,
        "new_empty": [r["id"] for r in changed if r["empty"] == [False, True]],
        "leading_deletion_increases": [
            r["id"] for r in changed if r["leading_deletions"][1] > r["leading_deletions"][0]
        ],
        "new_false_finals": sorted(set(candidate["false_finals"]) - set(reference["false_finals"])),
        "endpoint_boundaries_equal": reference["endpoint_boundaries"]
        == candidate["endpoint_boundaries"],
        "both_realtime": reference["pacing"] == candidate["pacing"] == "realtime",
        "scope_differences": [
            key
            for key in ("pacing", "source_commit", "warmup_input")
            if reference[key] != candidate[key]
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path, help="비교명 → [원본 실행, 후보 실행] 배열 JSON")
    parser.add_argument("--low-volume", type=Path, required=True)
    args = parser.parse_args()
    pairs = json.loads(args.plan.read_text())
    gains = {r["id"]: r["gain_db"] for r in read_jsonl(args.low_volume) if "gain_db" in r}
    summarize = runpy.run_path(str(B5_1))["summarize"]
    workers, rows, comparisons = {}, {}, {}
    for label, paths in pairs.items():
        for path in paths:
            if path not in workers:
                run = Path(path)
                workers[path] = load_worker(run)
                rows[path] = compact(run, workers[path], gains, summarize)
        before, after = [workers[p] for p in paths]
        differences = mismatch(before, after)
        if differences:
            raise ValueError(f"{label} 입력·모델 대조 불일치 {differences}")
        comparisons[label] = {"runs": paths, **compare(*(rows[p] for p in paths))}
    print(
        json.dumps(
            {"schema_version": 1, "comparisons": comparisons, "runs": rows},
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
