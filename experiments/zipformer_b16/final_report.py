"""회수한 B19 실측에서 공개 가능한 수치와 동등성 판정만 집계한다."""

import argparse
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

from edge_asr.artifacts import digest, iter_jsonl, read_json, write_json
from edge_asr.captions.sidecar import iter_caption_events
from edge_asr.metrics import normalize
from edge_asr.tools.reports.stream_parity import compare as compare_stream
from edge_asr.viewer.boundary_errors import paired_word_display, word_display_delays
from edge_asr.viewer.continuity import continuity
from edge_asr.viewer.onsets import annotated_words
from experiments.zipformer_b10b.report import display_wait
from experiments.zipformer_b12a.report import system_core_usage, timing
from experiments.zipformer_b14.report import decoder_transcripts
from experiments.zipformer_b16.report import sums

ANNOTATION = Path("data/evaluation/zipformer-e0-20261130-01/natural-extra.jsonl")
MEMORY = ("Pss_kib", "Rss_kib", "Pss_Anon_kib", "Pss_File_kib", "tree_pss_kib")
SCORES = ("cer", "errors", "reference_characters", "substitutions", "deletions", "insertions")


def memory(profile, start, end):
    samples = [s for s in iter_jsonl(profile) if start <= s["monotonic_s"] <= end]
    summary = {
        key: {
            "first": values[0] if values else None,
            "peak": max(values, default=None),
            "last": values[-1] if values else None,
        }
        for key in MEMORY
        if (values := [s[key] / 1024 for s in samples if key in s])
    }
    windows = defaultdict(list)
    for row in samples:
        windows[int((row["monotonic_s"] - start) // 300) * 300].append(row)
    feeder = [
        p for row in samples for p in row.get("related_processes", []) if p["role"] == "feeder"
    ]
    guards = [
        p for row in samples for p in row.get("related_processes", []) if p["role"] == "guard"
    ]
    return {
        "input_samples": len(samples),
        "mib": summary,
        "worker_pss_change_mib": (samples[-1]["Pss_kib"] - samples[0]["Pss_kib"]) / 1024
        if len(samples) > 1
        else None,
        "pss_change_mib_per_hour_between_first_last": 3600
        * (samples[-1]["Pss_kib"] - samples[0]["Pss_kib"])
        / (1024 * (samples[-1]["monotonic_s"] - samples[0]["monotonic_s"]))
        if len(samples) > 1
        else None,
        "five_minute_mib": {
            at: {k: timing([s[k] / 1024 for s in rows if k in s]) for k in MEMORY}
            for at, rows in windows.items()
        },
        "guard_pss_mib": timing([p["Pss_kib"] / 1024 for p in guards]),
        "feeder_pss_mib": timing([p["Pss_kib"] / 1024 for p in feeder]),
        "observed_affinity": {
            role: sorted({tuple(p["allowed_cpus"]) for p in rows if "allowed_cpus" in p})
            for role, rows in (("worker", samples), ("guard", guards), ("feeder", feeder))
        },
        "system_available_mib": timing(
            [s["system_memory"]["MemAvailable_kib"] / 1024 for s in samples if "system_memory" in s]
        ),
        "system_available_five_minute_mib": {
            at: timing(
                [
                    s["system_memory"]["MemAvailable_kib"] / 1024
                    for s in rows
                    if "system_memory" in s
                ]
            )
            for at, rows in windows.items()
        },
        "last_worker_sample_after_input_mib": next(
            (
                s["Pss_kib"] / 1024
                for s in reversed(list(iter_jsonl(profile)))
                if s["monotonic_s"] > end
            ),
            None,
        ),
    }


def queue_windows(run, telemetry, chunk_s):
    backlog = run / "stream/backlog.jsonl"
    if not backlog.is_file():
        return None
    windows = defaultdict(list)
    for row in iter_jsonl(backlog):
        windows[int(row["at_s"] // 300) * 300].append(row)
    waits = telemetry["queue_wait_s_values"]
    return {
        start: {
            "grid_max_queued_audio_s": max(r["queued_audio_s"] for r in rows),
            "grid_max_oldest_wait_s": max(r["oldest_wait_s"] for r in rows),
            "queue_wait_s": timing(waits[round(start / chunk_s) : round((start + 300) / chunk_s)])
            if not telemetry["dropped_chunks"]
            else None,
        }
        for start, rows in windows.items()
    }


def metrics(trial, *, annotation=None):
    run = trial / "run"
    guard = read_json(run / "execution.json") if (run / "execution.json").exists() else {}
    result = {
        "trial": trial.name,
        "guard_status": guard.get("status"),
        "guard_rejection": guard.get("rejection"),
        "guard_error_type": (guard.get("error", "") or "").partition(":")[0] or None,
        "address_space_limit_verified": guard.get("limit_verified"),
        "guard_exit": int((trial / "exit.txt").read_text())
        if (trial / "exit.txt").exists()
        else None,
    }
    if not (run / "worker.json").is_file():
        return result, None
    worker = read_json(run / "worker.json")
    result["worker_status"] = worker["status"]
    if worker["status"] != "completed":
        return result, None
    tel = worker["telemetry"]
    start = tel["t0_monotonic_ns"] / 1e9
    elapsed = tel["replay_elapsed_s"]
    elapsed_audio = worker["audio"]["duration_s"]
    end = start + elapsed_audio if worker["input_pacing"] == "realtime" else start + elapsed
    profile = trial / "pss.jsonl"
    thermal = [s for s in iter_jsonl(run / "thermal.jsonl") if start <= s["monotonic_s"] <= end]
    captions = run / "captions.jsonl"
    caption_delays = defaultdict(list)
    if captions.is_file():
        for row in iter_caption_events(captions):
            caption_delays[row["kind"]].append(row["published_s"] - row["raw_published_s"])
    jobs = list(iter_jsonl(run / "jobs.jsonl"))
    if annotation is None and elapsed_audio < 100:
        annotation = ANNOTATION
    labels = (
        annotated_words(annotation, worker["sources"], 16000)
        if annotation and worker["input_pacing"] == "realtime"
        else {}
    )
    clock = (trial / "resources.txt").read_text().split()
    display = (
        continuity(
            worker, jobs, speech_words=labels, word_starts={k: v[0][0] for k, v in labels.items()}
        )
        if worker["input_pacing"] == "realtime"
        else {}
    )
    words = word_display_delays(labels, jobs, 16000) if labels else None
    score = worker.get("final_transcript_score")
    backlog = tel.get("backlog")
    worker_cpu = worker["replay_resources"]["process_cpu_s"]
    feeder_cpu = tel.get("producer_cpu_s")
    elapsed_window = range(0, int(elapsed_audio) + 1, 300)
    result.update(
        replay_commit=(trial / "replay-commit.txt").read_text().strip(),
        guard_commit=(trial / "source-commit.txt").read_text().strip(),
        conditions=dict(
            cpu_max_khz=int(clock[0]), affinity=clock[1], threads=int(clock[2]), memory=clock[3]
        ),
        duration_s=elapsed_audio,
        elapsed_s=elapsed,
        pacing=worker["input_pacing"],
        manifest_sha256=worker["input_manifest_sha256"],
        pcm_sha256=worker["audio"]["sha256"],
        model_hashes={k: v["sha256"] for k, v in worker["model_files"].items()},
        runtime=worker["environment"]["runtime"],
        score={key: score[key] for key in SCORES} if score else None,
        decode_s=worker["partial_scheduler"]["decode_step_s"],
        decode_five_minute_s=worker["partial_scheduler"]["decode_5min_s"],
        rtf=elapsed / elapsed_audio if worker["input_pacing"] == "unpaced" else None,
        asr_init_s=worker["model_load"]["elapsed_s"],
        kiwi_init_s=worker.get("caption_display", {}).get("load_s"),
        replay_worker_cpu_s=worker_cpu,
        feeder_cpu_s=feeder_cpu,
        replay_cpu_pct_of_four_cores=100 * (worker_cpu + (feeder_cpu or 0)) / (4 * elapsed),
        queue_wait_s=timing(tel.get("queue_wait_s_values", [])),
        backlog={k: v for k, v in backlog.items() if not k.endswith("_values")}
        if backlog
        else None,
        queue_five_minute_s=queue_windows(run, tel, worker["input_chunk_ms"] / 1000),
        first_s=display.get("onsets", {}).get("seconds"),
        annotated_speech_fresh_gaps=display.get("annotated_speech_fresh_gaps"),
        meaningful_fresh_gap_s=display.get("meaningful_fresh_gap_s"),
        caption_updates=worker["content_updates"],
        audio_end_to_finish_s=tel.get("finalization_from_audio_end_s"),
        segment_end_to_final_s=worker["final_from_owned_end_s"],
        styled_from_raw_s={kind: timing(values) for kind, values in caption_delays.items()},
        kiwi_wait=display_wait(run),
        word_coverage={k: v for k, v in words.items() if k != "observations"} if words else None,
        drops=tel.get("dropped_chunks"),
        failures=worker["failed_calls"],
        missing_finals=len(worker["segments"]) - worker["final_count"],
        finals=worker["final_count"],
        boundary_reasons=Counter(s["reason"] for s in worker["segments"]),
        producer_complete=tel.get("producer_complete"),
        chunks=dict(planned=tel["planned_chunks"], processed=tel["processed_chunks"]),
        memory=memory(profile, start, end),
        system_cpu=system_core_usage(profile, start, end),
        system_cpu_five_minute={
            at: system_core_usage(profile, start + at, min(end, start + at + 300))
            for at in elapsed_window
        },
        log_bytes={str(p.relative_to(run)): p.stat().st_size for p in run.rglob("*.jsonl")},
        temperature_c=timing([s["temperature_mc"] / 1000 for s in thermal]),
        temperature_five_minute_c={
            at: timing([s["temperature_mc"] / 1000 for s in rows])
            for at, rows in temperature_windows(thermal, start).items()
        },
        arm_clock_mhz=timing([s["arm_clock_hz"] / 1e6 for s in thermal if s.get("arm_clock_hz")]),
        fan_rpm=timing([s["fan_rpm"] for s in thermal if s.get("fan_rpm") is not None]),
        throttled_samples=sum(bool(s["throttled_flags"]) for s in thermal),
        storage_min_free_bytes=min(
            (s["storage"]["free_bytes"] for s in thermal if "storage" in s), default=None
        ),
        restored_clock=(trial / "restored.txt").read_text().splitlines(),
    )
    return result, words


def temperature_windows(rows, start):
    windows = defaultdict(list)
    for row in rows:
        windows[int((row["monotonic_s"] - start) // 300) * 300].append(row)
    return windows


def compare(base, candidate, base_words, candidate_words):
    runs = (base / "run", candidate / "run")
    paces = tuple(read_json(run / "worker.json")["input_pacing"] for run in runs)
    proof = compare_stream(runs, pacing_modes=paces)
    if proof["native_tokens"] is not None:
        proof["native_token_events"] = [
            sum(1 for _ in iter_jsonl(run / "native-tokens.jsonl")) for run in runs
        ]
    # CPU 스레드·가드 커밋은 별도 조건에 남긴다. 인식 경계를 포함한 native 결과는 그대로 대조한다.
    proof["output_checks_pass"] = (
        all(
            value
            for key, value in proof["checks"].items()
            if key not in {"config", "source_commit", "settings"}
        )
        and proof["native_tokens"] is not False
    )
    if paces == ("realtime", "realtime"):
        proof["decoder_partial_and_final_text_equal"] = all(
            a == b for a, b in zip_longest(*(decoder_transcripts(run) for run in runs))
        )
        styled = [
            [
                (r["segment_id"], r["hypothesis"])
                for r in iter_caption_events(run / "captions.jsonl")
                if r["kind"] == "final"
            ]
            for run in runs
        ]
        proof.update(
            kiwi_finals_count=[len(x) for x in styled],
            kiwi_finals_equal=styled[0] == styled[1],
            kiwi_normalized_finals_equal=[(s, normalize(t)) for s, t in styled[0]]
            == [(s, normalize(t)) for s, t in styled[1]],
        )
    if base_words and candidate_words:
        pair = paired_word_display(base_words, candidate_words)
        keyed = [
            {
                (r["source"], r["word_index"], r["audio_end_frame"]): r["delay_s"]
                for r in w["observations"]
            }
            for w in (base_words, candidate_words)
        ]
        common = keyed[0].keys() & keyed[1].keys()
        for key, values in zip(("baseline_s", "candidate_s"), keyed, strict=True):
            pair[key]["p99"] = timing([values[i] for i in common])["p99"]
        proof["common_word_display"] = pair
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("sha256", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    count = sums(args.raw, args.sha256)
    runs = {
        trial.name: metrics(trial)
        for trial in sorted(args.raw.iterdir())
        if (trial / "exit.txt").is_file()
    }
    comparisons = {}
    for name, base in (
        ("short-candidate", "short-v12"),
        ("soak30-candidate", "soak30-v12"),
        ("soak30-2cores", "soak30-candidate"),
        ("two-cores", "short-candidate"),
        ("one-thread", "short-candidate"),
        ("one-core", "short-candidate"),
        ("clock2400", "short-candidate"),
        ("fast2400", "fast1500"),
        ("resume", "short-candidate"),
    ):
        if {name, base} <= runs.keys() and all(
            runs[t][0].get("worker_status") == "completed" for t in (base, name)
        ):
            comparisons[name] = compare(
                args.raw / base, args.raw / name, runs[base][1], runs[name][1]
            )
    if all(name in comparisons for name in ("one-thread", "one-core")):
        comparisons["one-core_vs_one-thread"] = compare(
            args.raw / "one-thread",
            args.raw / "one-core",
            runs["one-thread"][1],
            runs["one-core"][1],
        )
    preparation = {
        path.stem: {k: v for k, v in read_json(path).items() if k != "coordinates"}
        for path in sorted(args.raw.glob("prep*.json"))
    }
    write_json(
        args.output,
        {
            "schema_version": 1,
            "raw_receipt": {"file_count": count, "sha256": digest(args.sha256)},
            "isolated_pcm_preparation": preparation,
            "trials": {name: metrics for name, (metrics, _) in runs.items()},
            "comparisons": comparisons,
        },
    )


if __name__ == "__main__":
    main()
