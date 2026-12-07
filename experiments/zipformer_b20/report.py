"""B20 1배속 실측을 회수 영수증과 대조하여 본문 없이 요약한다."""

import argparse
import tomllib
from collections import Counter
from pathlib import Path

from edge_asr.artifacts import digest, iter_jsonl, read_json, write_json
from edge_asr.captions.incremental import skeleton
from edge_asr.captions.sidecar import iter_caption_events
from edge_asr.metrics import distribution
from experiments.zipformer_b16.final_report import metrics
from experiments.zipformer_b16.report import sums


def identity(row):
    return row["segment_id"], row["job_id"], row.get("revision", row["job_id"])


def caption_checks(run, worker):
    raw = {
        identity(r): r
        for r in iter_jsonl(run / "jobs.jsonl")
        if r["type"] == "result" and r["status"] == "success"
    }
    counts = Counter()
    changes = Counter()
    delays = {"partial": [], "final": []}
    caption_path = run / "captions.jsonl"
    if not caption_path.is_file():
        raise ValueError(f"Kiwi sidecar missing: {run}")
    for r in iter_caption_events(caption_path):
        original = raw[identity(r)]
        kind = r["kind"]
        counts[kind] += 1
        before, after = original["hypothesis"], r["hypothesis"]
        changes[kind] += before != after
        allowed = {skeleton(before)}
        if kind == "final":
            allowed.update((skeleton(before) + ".", skeleton(before) + "?"))
        delay = r["published_s"] - original["published_s"]
        if (
            original["kind"] != kind
            or original["published_s"] != r["raw_published_s"]
            or skeleton(after) not in allowed
            or not 0 <= delay <= 0.2000001
        ):
            raise ValueError(f"Kiwi body/clock mismatch: {run} {identity(r)}")
        delays[kind].append(delay)
    metadata = worker["caption_display"]
    policy = metadata["partial_spacing"]
    if (
        metadata.get("unavailable")
        or metadata["sidecar_encoding"] != "partial_prefix_v1"
        or (policy["policy"], policy["recent_chars"], policy["context_chars"]) != ("0.28", 80, 24)
    ):
        raise ValueError(f"Kiwi profile mismatch: {run}")
    raw_counts = Counter(r["kind"] for r in raw.values() if r["hypothesis"].strip())
    return {
        "raw_nonempty": dict(raw_counts),
        "kiwi_events": dict(counts),
        "kiwi_changed_text": dict(changes),
        "paired_publish_delay_s": {k: distribution(v, include_p99=True) for k, v in delays.items()},
        "partial_status": "PASS"
        if counts["partial"]
        else "OPEN"
        if raw_counts["partial"]
        else "N/A",
        "kept_body_and_clock_contract": True,
        "sidecar_sha256": digest(caption_path),
    }


def trial_summary(trial, *, annotation):
    summary, words = metrics(trial, annotation=annotation)
    if summary.get("worker_status") != "completed" or summary["guard_exit"]:
        return summary
    run = trial / "run"
    w = read_json(run / "worker.json")
    if (
        summary["pacing"] != "realtime"
        or not w["pipeline"]["complete"]
        or not w["telemetry"]["producer_complete"]
        or w["input_chunk_ms"] != 80
        or summary["conditions"]
        != {"cpu_max_khz": 1500000, "affinity": "0-3", "threads": 2, "memory": "unlimited"}
        or w["config"]["model"]["blank_penalty"] != 0.25
    ):
        raise ValueError(f"Unexpected replay settings: {trial}")
    checks = caption_checks(run, w)
    return {
        **{k: v for k, v in summary.items() if "five_minute" not in k},
        "sources": len(w["sources"]),
        "track_first_caption_s": w["first_caption_from_track_start_s"],
        "unscored_sources": sum(not source["reference"].strip() for source in w["sources"]),
        "gap_s": w["settings"]["gap_s"],
        "warmup_pcm_sha256": w["warmup_input"]["payload_float32_sha256"],
        "word_end_to_first_display": words["first_visible_word_end_delay_s"] if words else None,
        "word_annotations_count": words["annotated_words"] if words else 0,
        "caption_contract": checks,
        "native_trace_events": sum(1 for _ in iter_jsonl(run / "native-tokens.jsonl")),
        "native_trace_sha256": digest(run / "native-tokens.jsonl"),
        "worker_sha256": digest(run / "worker.json"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("sha256", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--b19", type=Path, required=True)
    args = parser.parse_args()
    count = sums(args.archive, args.sha256)
    collection = tomllib.loads(Path("configs/zipformer/comparison_collection.toml").read_text())
    annotations = collection["studio"]["annotations"]
    trials = {}
    for line in (args.archive / "trials.tsv").read_text().splitlines():
        key, path, _ = line.split("\t")
        trial = args.archive / key
        if not trial.exists():
            trials[key] = {"status": "OPEN", "manifest": path}
            continue
        annotation_path = annotations.get(key)
        annotation = Path(annotation_path) if annotation_path else False
        trials[key] = trial_summary(
            trial,
            annotation=annotation if annotation and annotation.is_file() else False,
        )
        trials[key]["manifest"] = path
    b19 = read_json(args.b19)
    reused = b19["trials"]
    write_json(
        args.output,
        {
            "schema_version": 1,
            "raw_archive": {"file_count": count, "sha256_list_digest": digest(args.sha256)},
            "trials": trials,
            "reused_b19": {
                key: reused[value]
                for key, value in (
                    ("paired", "short-candidate"),
                    ("stress", "soak30-candidate"),
                    ("b19_3600", "soak60"),
                    ("b19_10800", "soak180"),
                )
            },
            "reused_paired_word_comparison": b19["comparisons"]["short-candidate"][
                "common_word_display"
            ],
        },
    )


if __name__ == "__main__":
    main()
