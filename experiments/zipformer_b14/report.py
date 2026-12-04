"""Summarize B14 matched RP5 WAV runs, stage costs, and selection evidence."""

import argparse
import json
import re
from pathlib import Path

from edge_asr.artifacts import digest, iter_jsonl, write_json
from edge_asr.streaming import iter_decoder_events
from edge_asr.tools.reports.stream_parity import compare as parity
from edge_asr.viewer.boundary_errors import paired_word_display
from experiments.zipformer_b10b.report import E0, audit_compaction, display_wait, read, residency
from experiments.zipformer_b12a.report import timing, validate_supply
from experiments.zipformer_b12b.report import matched, run_metrics
from experiments.zipformer_b12c.report import score_totals
from experiments.zipformer_b13.report import bootstrap, differences, host_screen, score_summary

RUN = re.compile(r"(.+)-(fast|paced)-(80|100)-(.+)")


def decoder_log(run, worker):
    log = run / "stream/decoder.jsonl"
    if not log.exists():
        return None
    receipt = {"bytes": log.stat().st_size}
    encoding = worker["telemetry"].get("decoder_log_encoding")
    if not encoding:
        return receipt
    n_partials, reconstructed = 0, 0
    for row in iter_decoder_events(log):
        n_partials += row["type"] == "partial"
        reconstructed += len(json.dumps(row, ensure_ascii=False).encode()) + 1
    if n_partials != worker["telemetry"]["processed_chunks"]:
        raise ValueError(f"Decoded diagnostic rows and processed supply counts differ: {log}")
    return {
        **receipt,
        "encoding": encoding,
        "partial_rows": n_partials,
        "expanded_bytes": reconstructed,
    }


def compare(base, trial):
    first, (_, _, ref, words) = base
    second, (worker, _, raw, trial_words) = trial
    matched(read(first / "worker.json"), worker)
    if raw["model_sha256"] != ref["model_sha256"]:
        raise ValueError(f"Different model weights: {first}, {second}")
    quality = differences(ref, raw)
    quality["new_serious_onset"] = [
        row["id"]
        for row in quality["changed"]
        if row["leading_deletions"][1] >= 3
        and row["leading_deletions"][1] > row["leading_deletions"][0]
    ]
    quality["new_false_visible"] = sorted(
        set(raw["false_visible_sources"]) - set(ref["false_visible_sources"])
    )
    pace = worker["input_pacing"]
    if read(first / "worker.json")["input_chunk_ms"] != worker["input_chunk_ms"]:
        stages = validate_supply((first, second), worker, pacing=pace)
    else:
        stages = parity((first, second), pacing_modes=(pace, pace))
    return {
        "baseline": first.parent.name + "/" + first.name,
        "quality_delta": quality,
        "paired_bootstrap_95": bootstrap(ref, raw),
        "same_day_words": paired_word_display(words, trial_words)
        if words is not None and trial_words is not None
        else None,
        "parity": stages,
    }


def collect(root):
    gains = {r["id"]: r["gain_db"] for r in iter_jsonl(E0 / "low-volume.jsonl")}
    result, baseline, runs = {}, {}, {}
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        result[folder.name] = {"runs": {}}
        for run in sorted(folder.iterdir()):
            info = RUN.fullmatch(run.name)
            if not info or not (run / "worker.json").exists():
                continue
            suite, mode, _, variant = info.groups()
            annotation = (
                E0 / "natural-extra.jsonl"
                if mode == "paced" and suite in {"paired", "natural-extra"}
                else None
            )
            item = run_metrics(run, gains, annotation)
            worker, row, raw, _ = item
            if raw:
                runs[run] = item
                if variant == "stock":
                    baseline.setdefault((suite, mode), run)
                row["scored"] = score_totals(raw["rows"])
                if suite == "independent":
                    row["scored_by_corpus"] = {
                        corpus: score_totals([r for r in raw["rows"] if r["id"].startswith(label)])
                        for corpus, label in (("seoul", "seoul-"), ("fleurs", "fleurs-"))
                    }
                row["track_score"] = score_summary(row.get("track_score"))
                row["scheduler"] = worker["partial_scheduler"]
                row["source_commit"] = worker["source_commit"]
                row["model_sha256"] = raw["model_sha256"]
                if worker.get("input_gain"):
                    row["gain_metrics"] = worker["input_gain"]
                sample_pss = folder / f"{run.name}.pss.jsonl"
                if mode == "fast" and sample_pss.exists():
                    row["memory"] = residency(sample_pss, worker)
                row["audio"] = worker["audio"]
                row["input_manifest_sha256"] = worker["input_manifest_sha256"]
                row["model_load"] = worker.get("model_load")
                row["raw_jobs_bytes"] = (run / "jobs.jsonl").stat().st_size
                row["decoder_log"] = decoder_log(run, worker)
                row["native_finals"] = {
                    "text": worker["final_count"],
                    "endpoint": sum(
                        r.get("reason") == "native_endpoint" for r in worker["segments"]
                    ),
                    "empty": worker["partial_scheduler"].get("empty_endpoints"),
                    "pending": worker["pipeline"].get("partial_pending_on_end"),
                }
                receipt = run / "execution.json"
                row["execution_sha256"] = digest(receipt)
                row["raw_to_readable"] = display_wait(run)
                sidecar = run / "captions.jsonl"
                if sidecar.exists():
                    row["caption_compaction"] = audit_compaction(sidecar)
                    row["display"].pop("sample_partial", None)
            result[folder.name]["runs"][run.name] = row
    for run, item in runs.items():
        suite, mode, _, variant = RUN.fullmatch(run.name).groups()
        if variant == "stock":
            continue
        anchor = next(
            (p for p in runs if p.parent == run.parent and p.name == f"{suite}-{mode}-100-stock"),
            baseline.get((suite, mode)),
        )
        if anchor and anchor != run:
            comparison = compare((anchor, runs[anchor]), (run, item))
            result[run.parent.name]["runs"][run.name]["comparison"] = comparison
    return result


def confidence(path):
    data = read(path)
    rows = data["samples"]
    return {
        **{k: v for k, v in data.items() if k != "samples"},
        "sha256": digest(path),
        "sample_count": len(rows),
        "uncertain_at_onset": [r["id"] for r in rows if r["uncertain_first_1_2s"]],
        "totals": {
            name: sum(row[name] for row in rows)
            for name in (
                "reference_characters",
                "baseline_errors",
                "top_beam_then_greedy_errors",
                "oracle_including_baseline_errors",
                "greedy_joiner_calls",
                "extra_joiner_calls",
            )
        },
        "joiner_per_sample": timing(
            [r["extra_joiner_calls"] / r["greedy_joiner_calls"] for r in rows]
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--freeze", type=Path)
    args = parser.parse_args()
    root, host = args.run_root, args.run_root / "host"
    receipts = {
        p.name.removesuffix("-rp5.sha256"): {
            "sha256": digest(p),
            "count": len(p.read_text().splitlines()),
        }
        for p in sorted(host.glob("*-rp5.sha256"))
        if (host / p.name.replace(".sha256", "-verified.log")).exists()
    }
    result = {
        "schema_version": 1,
        "measurement_scope": "V1.1 CPU/1.5GHz; RP5 paced/fast and Host experiments labeled separately",
        "receipts": receipts,
        "independent_freeze": read(args.freeze) if args.freeze else None,
        "rp5": collect(root / "rp5"),
        "host_screen": host_screen(host / "screen"),
        "host_uncertainty": {p.stem: confidence(p) for p in sorted(host.glob("confidence-*.json"))},
        "heap_probe": {
            "scope": "Tracemalloc and manual glibc trim perturb this diagnostic; allocation scopes overlap.",
            "samples": list(iter_jsonl(host / "heap.jsonl"))
            if (host / "heap.jsonl").exists()
            else [],
        },
    }
    for name in ("browser-model-free", "studio-verification"):
        if (host / f"{name}.json").is_file():
            result[name.replace("-", "_")] = read(host / f"{name}.json")
    write_json(args.destination, result)


if __name__ == "__main__":
    main()
