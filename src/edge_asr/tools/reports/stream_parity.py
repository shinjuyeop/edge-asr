"""저장한 Transducer 실행의 입력·본문·경계·토큰을 벽시계와 분리해 대조한다."""

import argparse
import json
from itertools import zip_longest
from pathlib import Path

from edge_asr.artifacts import digest, iter_jsonl


def ordered_events(path):
    for row in iter_jsonl(path):
        yield {
            k: v
            for k, v in row.items()
            if k not in {"published_s", "inference_s", "started_monotonic_s", "queue_wait_s"}
        }


def compare(paths, *, pacing_modes=("realtime", "unpaced")):
    workers = [json.loads((path / "worker.json").read_text()) for path in paths]
    reference, candidate = workers
    identity = (
        "config",
        "model_files",
        "audio",
        "sources",
        "input_manifest_sha256",
        "input_chunk_ms",
        "warmup_input",
        "source_commit",
        "source_dirty",
    )
    event_counts = [0, 0]
    same_events = True
    for left, right in zip_longest(*(ordered_events(path / "jobs.jsonl") for path in paths)):
        event_counts[0] += left is not None
        event_counts[1] += right is not None
        same_events &= left == right
    token_files = [path / "native-tokens.jsonl" for path in paths]
    tokens = (
        digest(token_files[0]) == digest(token_files[1])
        or all(a == b for a, b in zip_longest(*(iter_jsonl(path) for path in token_files)))
        if all(path.is_file() for path in token_files)
        else None
    )
    checks = {
        "pacing_modes": tuple(w["input_pacing"] for w in workers) == pacing_modes,
        "trace_available_when_requested": all(
            not w["settings"].get("trace_native") or path.is_file()
            for w, path in zip(workers, token_files)
        ),
        "no_failed_calls": all(w["failed_calls"] == 0 for w in workers),
        **{key: key in reference and reference[key] == candidate.get(key) for key in identity},
        "runtime": reference["environment"]["runtime"] == candidate["environment"]["runtime"],
        "settings": {k: v for k, v in reference["settings"].items() if k != "fast"}
        == {k: v for k, v in candidate["settings"].items() if k != "fast"},
        "finished": all(
            w["status"] == "completed"
            and w["pipeline"]["complete"]
            and w["telemetry"]["complete"]
            and not w["telemetry"].get("dropped_chunks")
            and w["telemetry"]["planned_chunks"] == w["telemetry"]["processed_chunks"]
            for w in workers
        ),
        "coverage": reference["telemetry"]["processed_chunks"]
        == candidate["telemetry"]["processed_chunks"],
        "events": same_events,
        "empty_endpoints_and_steps": all(
            reference["partial_scheduler"][key] == candidate["partial_scheduler"][key]
            for key in ("empty_endpoints", "decode_steps")
        ),
        **{
            key: reference.get(key) == candidate.get(key)
            for key in ("segments", "hypothesis", "failed_calls", "final_transcript_score")
        },
    }
    if any("input_gain" in worker for worker in workers):
        checks["input_gain"] = all("input_gain" in worker for worker in workers) and {
            key: value
            for key, value in reference["input_gain"].items()
            if key not in {"chunk_wall_s", "total_wall_s"}
        } == {
            key: value
            for key, value in candidate["input_gain"].items()
            if key not in {"chunk_wall_s", "total_wall_s"}
        }
    elapsed = [w["telemetry"]["replay_elapsed_s"] for w in workers]
    return {
        "equivalent": all(checks.values()) and tokens is not False,
        "checks": checks,
        "native_tokens": tokens,
        "events": event_counts,
        "supply_and_drain_s": elapsed,
        "saved_s": elapsed[0] - elapsed[1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs=2, metavar="실행")
    result = compare(parser.parse_args().runs)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["equivalent"] else 1
