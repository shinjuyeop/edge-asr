"""Summarize B14 matched RP5 WAV runs, stage costs, and selection evidence."""

import argparse
import json
import re
from itertools import zip_longest
from pathlib import Path

from edge_asr.artifacts import digest, iter_jsonl, read_json, write_json
from edge_asr.captions.sidecar import iter_caption_events
from edge_asr.metrics import normalize
from edge_asr.streaming import iter_decoder_events
from edge_asr.tools.reports.stream_parity import compare as parity
from edge_asr.viewer.boundary_errors import paired_word_display
from edge_asr.viewer.onsets import annotated_words
from experiments.zipformer_b10b.report import E0, audit_compaction, display_wait, residency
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


def decoder_transcripts(run):
    for row in iter_decoder_events(run / "stream/decoder.jsonl"):
        if row["type"] in ("partial", "final"):
            yield row["type"], row.get("index"), row["text"]


def retained_state(run, worker, sample_path):
    telemetry = worker["telemetry"]
    origin = telemetry["t0_monotonic_ns"] / 1e9
    end = telemetry["replay_elapsed_s"]
    resume = next(
        (row for row in worker["sources"] if row["id"] == "resume-after-12s-silence"), None
    )
    silence_end = resume["start"] / worker["audio"]["sample_rate_hz"] + 12 if resume else None
    resumed = None
    lengths = {}
    for row in iter_jsonl(run / "jobs.jsonl"):
        if row.get("type") == "result" and row.get("kind") == "partial":
            window = int(row["published_s"] // 300) * 300
            lengths[window] = max(lengths.get(window, 0), len(row.get("hypothesis") or ""))
        if (
            silence_end is not None
            and resumed is None
            and row.get("type") == "result"
            and row.get("displayed")
            and row["published_s"] >= silence_end
            and row["end_frame"] > resume["start"]
        ):
            resumed = row["published_s"] - silence_end
    fields = ("Pss_kib", "Pss_Anon_kib", "Pss_File_kib", "Rss_kib", "jobs_bytes", "captions_bytes")
    points = [
        {"at_s": row["monotonic_s"] - origin, **{key: row.get(key) for key in fields}}
        for row in iter_jsonl(sample_path)
        if row["monotonic_s"] >= origin + end
    ]
    return {
        "max_partial_chars_per_300s": lengths,
        "first_body_from_end_of_12s_pcm_silence_s": resumed,
        "after_input_while_worker_alive": points[::3],
        "payload_bytes": {
            name: path.stat().st_size
            for name in (
                "jobs.jsonl",
                "captions.jsonl",
                "stream/decoder.jsonl",
                "native-tokens.jsonl",
                "console.log",
            )
            if (path := run / name).is_file()
        },
    }


def endpoint_events(run, worker, annotation):
    sources = worker["sources"]
    rate = worker["audio"]["sample_rate_hz"]
    labels = annotated_words(annotation, sources, rate) if annotation else {}
    callbacks = {
        row["segment_id"]: row
        for row in iter_jsonl(run / "jobs.jsonl")
        if row["type"] == "result" and row.get("kind") == "final"
    }
    internal = []
    for segment in worker["segments"]:
        if segment.get("reason") != "native_endpoint":
            continue
        boundary = segment["owned_end_frame"]
        source = next((r for r in sources if r["start"] < boundary < r["end"]), None)
        if not source:
            continue
        row = callbacks[segment["segment_id"]]
        words = labels.get(source["id"], ())
        internal.append(
            {
                "source": source["id"],
                "pcm_boundary_s": boundary / rate,
                "characters": len(normalize(row.get("hypothesis") or "")),
                "in_annotated_word": any(start < boundary < end for start, end, _ in words)
                if words
                else None,
            }
        )
    styled = run / "captions.jsonl"
    final_delays = (
        [
            row["published_s"] - row["raw_published_s"]
            for row in iter_caption_events(styled)
            if row.get("kind") == "final"
        ]
        if styled.is_file()
        else []
    )
    return {"inside_source": internal, "raw_final_to_kiwi_s": timing(final_delays)}


def compare(base, trial):
    first, (_, _, ref, words) = base
    second, (worker, _, raw, trial_words) = trial
    matched(read_json(first / "worker.json"), worker)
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
    if read_json(first / "worker.json")["input_chunk_ms"] != worker["input_chunk_ms"]:
        stages = validate_supply((first, second), worker, pacing=pace)
    else:
        stages = parity((first, second), pacing_modes=(pace, pace))
        if worker["telemetry"].get("decoder_log_encoding"):
            stages["decoder_text_and_supply_index"] = all(
                a == b
                for a, b in zip_longest(decoder_transcripts(first), decoder_transcripts(second))
            )
    displays = [first / "captions.jsonl", second / "captions.jsonl"]
    styled_finals = None
    if all(p.is_file() for p in displays):
        left, right = (
            [
                (r["segment_id"], r["hypothesis"])
                for r in iter_caption_events(p)
                if r["kind"] == "final"
            ]
            for p in displays
        )
        styled_finals = {
            "stored_counts": [len(left), len(right)],
            "exact_text_and_segment": left == right,
            "same_normalized_body_and_segment": [(s, normalize(t)) for s, t in left]
            == [(s, normalize(t)) for s, t in right],
        }
    return {
        "baseline": first.parent.name + "/" + first.name,
        "quality_delta": quality,
        "paired_bootstrap_95": bootstrap(ref, raw),
        "same_day_words": paired_word_display(words, trial_words)
        if words is not None and trial_words is not None
        else None,
        "parity": stages,
        "styled_finals": styled_finals,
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
                if suite in {"long5", "stress"} and sample_pss.exists():
                    row["retained_state"] = retained_state(run, worker, sample_pss)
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
                row["endpoint_events"] = endpoint_events(run, worker, annotation)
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
    data = read_json(path)
    rows = data["samples"]
    tokens = [token for row in rows for token in row["token_observations"]]
    positives = [token for token in tokens if token["error"]]
    negatives = [token for token in tokens if not token["error"]]
    auc = {}
    for metric, sign in (
        ("margin", -1),
        ("blank_margin", -1),
        ("posterior_temperature2", -1),
        ("entropy_temperature2", 1),
    ):
        pairs = [(a[metric] - b[metric]) * sign for a in positives for b in negatives]
        auc[metric] = (
            sum(1 if value > 0 else 0.5 if value == 0 else 0 for value in pairs) / len(pairs)
            if pairs
            else None
        )
    threshold = data["margin_gate"]
    return {
        **{k: v for k, v in data.items() if k != "samples"},
        "sha256": digest(path),
        "sample_count": len(rows),
        "token_error_rank_auc": auc,
        "token_margin_gate": {
            "wrong_captured": sum(row["margin"] <= threshold for row in positives),
            "wrong_total": len(positives),
            "right_captured": sum(row["margin"] <= threshold for row in negatives),
            "right_total": len(negatives),
        },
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
        "selection": read_json(host / "selection.json")
        if (host / "selection.json").is_file()
        else None,
        "independent_freeze": read_json(args.freeze) if args.freeze else None,
        "rp5": collect(root / "rp5"),
        "host_screen": {
            folder.name: host_screen(folder)
            for folder in sorted((host / "screen").glob("*"))
            if folder.is_dir()
        },
        "host_uncertainty": {p.stem: confidence(p) for p in sorted(host.glob("confidence-*.json"))},
        "heap_probe": {
            "scope": "Tracemalloc and manual glibc trim perturb this diagnostic; allocation scopes overlap.",
            "host": list(iter_jsonl(host / "heap.jsonl")) if (host / "heap.jsonl").exists() else [],
            "rp5": list(iter_jsonl(root / "rp5/heap/heap.jsonl"))
            if (root / "rp5/heap/heap.jsonl").exists()
            else [],
        },
    }
    for name in ("browser-model-free", "browser-release-recheck", "studio-verification"):
        if (host / f"{name}.json").is_file():
            result[name.replace("-", "_")] = read_json(host / f"{name}.json")
    write_json(args.destination, result)


if __name__ == "__main__":
    main()
