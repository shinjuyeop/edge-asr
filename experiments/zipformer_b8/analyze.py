"""B7/B8 실제 재생의 원전사·표시 이벤트·열과 독립 평가 판정을 검산한다."""

import argparse
import json
import tomllib
from pathlib import Path

from edge_asr.artifacts import digest, read_jsonl
from edge_asr.captions.format import NOTATION, skeleton, whitespace_positions
from edge_asr.captions.sidecar import iter_caption_events
from edge_asr.metrics import distribution, normalize
from edge_asr.tools.reports import stream_parity
from edge_asr.viewer.analysis import source_metrics
from edge_asr.viewer.boundary_errors import aligned_edits, paired_word_display
from experiments.zipformer_b5_2 import compare as b5
from experiments.zipformer_b6b.report import replay


def preserves_text(raw, displayed):
    body = skeleton(raw)
    if skeleton(displayed) not in {body, body + ".", body + "?"}:
        return False
    whitespace_changed = whitespace_positions(raw) ^ whitespace_positions(displayed)
    return not any(
        NOTATION.fullmatch(body[i - 1]) and NOTATION.fullmatch(body[i])
        for i in whitespace_changed
        if 0 < i < len(body)
    )


def load(run, annotation=None):
    worker = json.loads((run / "worker.json").read_text())
    summary, details, words = replay(run, worker, {}, annotation)
    scheduler = worker["partial_scheduler"]
    summary.update(
        audio=worker["audio"],
        native_decode_s=scheduler["decode_wall_s"],
        native_rtf=scheduler["decode_wall_s"] / summary["audio_s"],
        decode_5min_s=scheduler.get("decode_5min_s"),
        thermal_scope="audio supply through drain",
        warmup=worker["warmup_input"],
        wall_to_audio_ratio=summary["elapsed_s"] / summary["audio_s"],
        telemetry={
            k: distribution(v, include_p99=True) if k.endswith("_values") else v
            for k, v in worker["telemetry"].items()
        },
        scored_sources=details["scored_sources"],
        empty_sources=[
            row["id"] for row in details["rows"] if row["score"] and row["score"]["empty"]
        ],
    )
    if words:
        summary["word_display"] = {
            key: value for key, value in words.items() if key != "observations"
        }
    stats = worker["telemetry"]
    if "backlog" in stats:
        summary["telemetry"]["backlog"] = {
            k: distribution(v, include_p99=True) if k.endswith("_values") else v
            for k, v in stats["backlog"].items()
        }
    if (
        not worker["pipeline"]["complete"]
        or stats["planned_chunks"] != stats["processed_chunks"]
        or stats.get("dropped_chunks")
        or worker["source_dirty"]
        or summary["failed_calls"]
        or summary["final_count"] != summary["segment_count"]
    ):
        raise ValueError(f"입력·확정 배출이 완료된 깨끗한 실행이 필요합니다. {run}")
    records = read_jsonl(run / "jobs.jsonl")
    by_id = {e["job_id"]: e for e in records if e["type"] == "result" and e["kind"] == "final"}
    captions = run / "captions.jsonl"
    displayed = (
        [row for row in iter_caption_events(captions) if row.get("kind", "final") == "final"]
        if captions.is_file()
        else []
    )
    applied = {}
    for event in displayed:
        job = event["job_id"]
        raw = by_id[job]
        if (
            job in applied
            or raw["status"] != "success"
            or event["raw_published_s"] != raw["published_s"]
            or event["published_s"] < raw["published_s"]
            or any(
                event[key] != raw[key]
                for key in ("segment_id", "revision", "start_frame", "end_frame")
            )
            or normalize(raw["hypothesis"]) != normalize(event["hypothesis"])
            or not preserves_text(raw["hypothesis"], event["hypothesis"])
        ):
            raise ValueError(f"후처리와 원전사 계약 불일치. {run} / {job}")
        applied[job] = event
    if "caption_display" in worker:
        policy = worker["caption_display"]
        if policy["counts"].get("formatted", 0) != len(displayed):
            raise ValueError(f"후처리 이벤트 로그 개수 불일치. {run}")
        summary["caption_display"] = {
            **policy,
            "events": len(displayed),
            "meaning_changes": 0,
            "display_refreshes_after_final": len(displayed),
            "sha256": digest(captions) if captions.exists() else None,
        }
    if worker["input_pacing"] == "realtime":
        t0 = stats["t0_monotonic_ns"] / 1e9
        rss = worker["replay_resources"]["resources"].get("rss_samples", [])
        thermal = [
            row
            for row in read_jsonl(run / "thermal.jsonl")
            if 0 <= row["monotonic_s"] - t0 <= summary["elapsed_s"]
        ]
        windows = {}
        for start in map(int, summary["decode_5min_s"] or {}):
            observed = [
                r["rss_mib"]
                for r in rss
                if start <= r["monotonic_s"] - t0 < start + 300 and r["rss_mib"] is not None
            ]
            heat = [r for r in thermal if start <= r["monotonic_s"] - t0 < start + 300]
            windows[start] = {
                "rss_mib": distribution(observed),
                "temperature_c": distribution(
                    [r["temperature_mc"] / 1000 for r in heat if r["temperature_mc"] is not None]
                ),
                "current_limit_samples": sum(bool(r["current_limits"]) for r in heat),
            }
        summary["system_5min"] = windows
        rendered = [
            {**e, "published_s": applied[e["job_id"]]["published_s"]}
            if e["type"] == "result" and e["kind"] == "final" and e["job_id"] in applied
            else e
            for e in records
        ]
        original_rows = source_metrics(worker["sources"], records)["rows"]
        shown_rows = source_metrics(worker["sources"], rendered)["rows"]
        summary["display_final_s"] = distribution(
            [
                r["file_end_s"]
                for r in shown_rows
                if r["file_end_s"] is not None and not r["ambiguous_final"]
            ]
        )
        summary["first_observed_body_s"] = distribution(
            [r["first_s"] for r in original_rows if r["first_s"] is not None]
        )
        summary["first_four_s"] = distribution(
            [r["first4_s"] for r in original_rows if r["first4_s"] is not None]
        )
        if len(worker["sources"]) == 2 and worker["sources"][1]["id"] == "resume-after-12s-silence":
            resume = worker["sources"][1]
            onset = (resume["start"] + 12 * 16000) / 16000
            resume_events = [
                r
                for r in records
                if r["type"] == "result" and r["displayed"] and r["start_frame"] >= resume["start"]
            ]
            summary["stress_resume"] = {
                "speech_after_silence_at_s": onset,
                "first_after_12s_s": next((r["published_s"] - onset for r in resume_events), None),
                "first_hypothesis": next((r["hypothesis"] for r in resume_events), None),
                "finals": [r["hypothesis"] for r in resume_events if r["kind"] == "final"],
            }
    return summary, details, words


def pair(old, new, annotation=None):
    a, before, words_a = load(old, annotation)
    b, after, words_b = load(new, annotation)
    proof = stream_parity.compare([old, new])
    checks = proof["checks"]
    for key in (
        "audio",
        "model_files",
        "sources",
        "input_manifest_sha256",
        "input_chunk_ms",
        "warmup_input",
        "runtime",
        "settings",
        "finished",
    ):
        if not checks[key]:
            raise ValueError(f"대조 조건 불일치: {key}")
    comparison = b5.compare(before, after)
    comparison["changed"] = [
        {k: v for k, v in row.items() if k not in ("reference", "hypothesis")}
        for row in comparison["changed"]
    ]
    return {
        "paths": [str(old), str(new)],
        "baseline": a,
        "candidate": b,
        "output": comparison,
        "parity": proof,
        "common_words": paired_word_display(words_a, words_b) if words_a and words_b else None,
    }


def track_prefixes(run):
    worker = json.loads((run / "worker.json").read_text())
    sources = [(row["id"], normalize(row["reference"])) for row in worker["sources"]]
    _, edits = aligned_edits("".join(text for _, text in sources), normalize(worker["hypothesis"]))
    deletions = {i for op, i, _ in edits if op == "D"}
    cursor, prefixes = 0, {}
    for source, text in sources:
        count = 0
        while count < len(text) and cursor + count in deletions:
            count += 1
        prefixes[source] = count
        cursor += len(text)
    return prefixes


def decide(seoul, cv):
    gates = tomllib.loads(Path("configs/zipformer/b8-validation.toml").read_text())["gates"]
    prefix_min = gates["leading_deletion_reject_increase_chars"]
    pairs = (seoul, cv)
    scores = [
        {
            key: sum(pair[arm]["track_score"][key] for pair in pairs)
            for key in (
                "errors",
                "insertions",
                "substitutions",
                "deletions",
                "reference_characters",
            )
        }
        for arm in ("baseline", "candidate")
    ]
    for score in scores:
        score["cer"] = score["errors"] / score["reference_characters"]
    onset_failures = [
        row
        for pair in pairs
        for row in pair["output"]["changed"]
        if row["leading_deletions"][1] - row["leading_deletions"][0] >= prefix_min
    ]
    ambiguous_audit = {}
    for pair in pairs:
        before, after = (track_prefixes(Path(path)) for path in pair["paths"])
        reviewed = {row["id"] for row in pair["output"]["changed"]}
        ambiguous_audit.update(
            {
                source: [old, after[source]]
                for source, old in before.items()
                if source not in reviewed and abs(after[source] - old) >= prefix_min
            }
        )
    words = seoul["common_words"]
    gap = [
        seoul[arm]["caption_metrics"]["annotated_speech_fresh_gaps"]["gap_s"]["p95"]
        for arm in ("baseline", "candidate")
    ]
    checks = {
        "overall_improves": scores[1]["errors"] < scores[0]["errors"],
        "cohort_cer_within_limit": all(
            100 * (p["candidate"]["track_score"]["cer"] - p["baseline"]["track_score"]["cer"])
            <= gates["cohort_cer_max_increase_pp"]
            for p in pairs
        ),
        "no_new_empty": not any(p["output"]["new_empty"] for p in pairs),
        "no_new_severe_prefix_deletion": not onset_failures
        and all(new - old < prefix_min for old, new in ambiguous_audit.values()),
        "word_p95_within_limit": bool(
            words
            and words["common_matched_words"]
            and words["candidate_s"]["p95"] is not None
            and words["candidate_s"]["p95"] - words["baseline_s"]["p95"]
            <= gates["common_word_p95_max_increase_s"]
        ),
        "speech_gap_p95_within_limit": all(x is not None for x in gap)
        and gap[1] - gap[0] <= gates["annotated_gap_p95_max_increase_s"],
    }
    return {
        "checks": checks,
        "leading_deletion_failures": onset_failures,
        "full_track_alignment_audit_other_sources": ambiguous_audit,
        "scores": scores,
        "selected_blank_penalty": 0.25 if all(checks.values()) else 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    opts = parser.parse_args()
    if len(opts.runs) == 1:
        result = load(opts.runs[0], opts.annotation)[0]
    elif len(opts.runs) == 2:
        result = pair(*opts.runs, opts.annotation)
    elif len(opts.runs) == 4:
        seoul = pair(*opts.runs[:2], opts.annotation)
        cv = pair(*opts.runs[2:])
        result = {"seoul": seoul, "common_voice": cv, "decision": decide(seoul, cv)}
    else:
        parser.error("실행 한 개, 대조 한 쌍 또는 L4 서울·CV 두 쌍이 필요합니다.")
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
