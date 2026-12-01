"""B5-1 원시 기록에서 비교별 문두 누락과 E0 지표를 추출한다."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from edge_asr.artifacts import read_jsonl
from edge_asr.metrics import character_errors, distribution, normalize
from edge_asr.qwen.viewer.analysis import source_metrics
from edge_asr.qwen.viewer.boundary_errors import aligned_edits


def score_row(row):
    if row["ambiguous_final"] or not normalize(row["reference"]):
        return None
    score = character_errors(row["reference"], row["final_hypothesis"])
    ref, hyp = score.pop("normalized_reference"), score.pop("normalized_hypothesis")
    deleted = {index for op, index, _ in aligned_edits(ref, hyp)[1] if op == "D"}
    score["leading_deletions"] = next((i for i in range(len(ref)) if i not in deleted), len(ref))
    score["empty"] = not hyp
    return score


def observed_token(rows, source, *, body):
    for row in rows:
        if not source["start"] < row["end_frame"] <= source["end"]:
            continue
        selected = next(
            (
                (i, t)
                for i, t in enumerate(row["tokens"])
                if not body or any(c.isalnum() for c in t)
            ),
            None,
        )
        if selected is not None:
            i, token = selected
            return {
                "token": token,
                "snapshot_available_ms": (row["end_frame"] - source["start"]) / 16,
                "token_time_s": row["timestamps"][i],
                "segment_start_time_s": row["start_time"],
            }
    return None


def summarize(run, gains, *, worker=None):
    if worker is None:
        worker = json.loads((run / "worker.json").read_text())
    if worker.get("status") != "completed" or not worker.get("telemetry", {}).get("complete"):
        raise ValueError(f"배출이 완료된 실행이 필요합니다. {run}")
    events = read_jsonl(run / "jobs.jsonl")
    trace = run / "native-tokens.jsonl"
    tokens = read_jsonl(trace) if trace.exists() else []
    rows = source_metrics(worker["sources"], events)["rows"]
    by_gain, scored = defaultdict(list), []
    paced = worker.get("input_pacing") == "realtime"
    for row in rows:
        score = score_row(row)
        scored.append(
            {
                "id": row["id"],
                "reference": row["reference"],
                "hypothesis": row["final_hypothesis"],
                "ambiguous": row["ambiguous_final"],
                "score": score,
                "first_text": row["first_text"],
                "first_text_s": row["first_s"] if paced else None,
                "native_first_observed": observed_token(tokens, row, body=False),
                "native_body_observed": observed_token(tokens, row, body=True),
            }
        )
        if score is not None and row["id"] in gains:
            by_gain[gains[row["id"]]].append(score)
    replay = worker["replay_resources"]
    result = {
        "run": run.name,
        "source_commit": worker["source_commit"],
        "status": worker["status"],
        "pacing": worker.get("input_pacing"),
        "pcm_sha256": worker["audio"]["sha256"],
        "source_count": len(rows),
        "ambiguous_finals": sum(r["ambiguous_final"] for r in rows),
        "dropped_chunks": worker["telemetry"].get("dropped_chunks") if paced else None,
        "failed_calls": worker["failed_calls"],
        "final_count": worker["final_count"],
        "segment_count": len(worker["segments"]),
        "visible_partials": sum(
            e.get("kind") == "partial" and e.get("displayed", False) for e in events
        ),
        "final_transcript": worker["hypothesis"],
        "track_score": {
            k: v
            for k, v in (worker.get("final_transcript_score") or {}).items()
            if not k.startswith("normalized_")
        },
        "gain_buckets": {
            key: {
                k: sum(score[k] for score in values)
                for k in (
                    "errors",
                    "reference_characters",
                    "substitutions",
                    "insertions",
                    "deletions",
                    "empty",
                )
            }
            for key, values in by_gain.items()
        },
        "decode_step_s": worker["partial_scheduler"]["decode_step_s"],
        "process_cpu_s": replay["process_cpu_s"],
        "cpu_pct_4core": 25 * replay["process_cpu_s"] / replay["elapsed_s"],
        "first_body_s": distribution([r["first_s"] for r in rows if r["first_s"] is not None])
        if paced
        else None,
        "source_end_to_final_s": distribution(
            [
                r["file_end_s"]
                for r in rows
                if r["file_end_s"] is not None and not r["ambiguous_final"]
            ]
        )
        if paced
        else None,
        "chunk_processing_s": distribution(worker["telemetry"].get("chunk_processing_s_values", []))
        if paced
        else None,
        "input_gain": worker.get("input_gain"),
        "audio_accelerator": worker.get("audio_accelerator"),
        "rows": scored,
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--low-volume", type=Path)
    args = parser.parse_args()
    gains = (
        {row["id"]: row["gain_db"] for row in read_jsonl(args.low_volume) if "gain_db" in row}
        if args.low_volume
        else {}
    )
    print(json.dumps([summarize(run, gains) for run in args.runs], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
