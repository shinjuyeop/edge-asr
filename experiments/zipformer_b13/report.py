"""Compare complete RP5 runs and keep paired uncertainty and utterance regressions."""

import argparse
import json
import random
import runpy
from pathlib import Path

from edge_asr.artifacts import digest, read_jsonl, write_json
from edge_asr.viewer.boundary_errors import paired_word_display
from experiments.zipformer_b5_2.compare import B5_1, compact, compare, load_worker
from experiments.zipformer_b10a.report import E0
from experiments.zipformer_b12a.report import profile_timings
from experiments.zipformer_b12b.report import matched, run_metrics
from experiments.zipformer_b12c.report import score_totals


def bootstrap(ref, trial):
    base = {row["id"]: row["score"] for row in ref["rows"] if row["score"] is not None}
    pairs = [
        (row["score"]["errors"] - base[row["id"]]["errors"], row["score"]["reference_characters"])
        for row in trial["rows"]
        if row["score"] is not None and row["id"] in base and row["score"]["reference_characters"]
    ]
    if len(pairs) < 2:
        return None
    rng = random.Random(20261204)
    ratios = []
    for _ in range(2000):
        sample = rng.choices(pairs, k=len(pairs))
        ratios.append(sum(p[0] for p in sample) / sum(p[1] for p in sample))
    ratios.sort()
    return {
        "unit": "source",
        "pairs": len(pairs),
        "cer_difference": sum(p[0] for p in pairs) / sum(p[1] for p in pairs),
        "p2_5": ratios[50],
        "p97_5": ratios[1949],
    }


def score_summary(score):
    return (
        {
            k: v
            for k, v in score.items()
            if k not in {"normalized_reference", "normalized_hypothesis"}
        }
        if score is not None
        else None
    )


def differences(ref, raw):
    result = compare(ref, raw)
    result["changed"] = [
        {k: v for k, v in row.items() if k not in {"reference", "hypothesis"}}
        for row in result["changed"]
    ]
    return result


def collect(archive):
    all_runs = {}
    sets = []
    baselines = {}
    gains = {r["id"]: r["gain_db"] for r in read_jsonl(E0 / "low-volume.jsonl")}
    for folder in sorted(archive.iterdir()):
        if not folder.is_dir():
            continue
        groups = {}
        for run in sorted(folder.glob("*-100-*")):
            if (run / "worker.json").is_file() and (run / "execution.json").is_file():
                group, variant = run.name.split("-100-", 1)
                annotation = (
                    E0 / "natural-extra.jsonl"
                    if group in {"paired-paced", "natural-extra-paced"}
                    else None
                )
                groups.setdefault(group, {})[variant] = (
                    run_metrics(run, gains, annotation),
                    digest(run / "execution.json"),
                )
        sets.append((folder.name, groups))
        for group, entries in groups.items():
            if "stock" in entries:
                baselines.setdefault(group, entries["stock"])
    for name, groups in sets:
        for group, entries in groups.items():
            report = {}
            baseline = entries.get("stock") or baselines.get(group)
            for variant, ((worker, metrics, raw, words), receipt) in entries.items():
                row = {**metrics, "receipt_sha256": receipt}
                row["track_score"] = score_summary(row.get("track_score"))
                if display := row.get("display"):
                    row["display"] = {k: v for k, v in display.items() if k != "sample_partial"}
                if raw:
                    row["scored"] = score_totals(raw["rows"])
                if baseline and baseline[0][2] and raw:
                    (base, _, ref, ref_words), _ = baseline
                    matched(base, worker)
                    changed = differences(ref, raw)
                    changed["new_serious_onset"] = [
                        row["id"]
                        for row in changed["changed"]
                        if row["leading_deletions"][1] >= 3
                        and row["leading_deletions"][1] > row["leading_deletions"][0]
                    ]
                    changed["new_false_visible"] = sorted(
                        set(raw["false_visible_sources"]) - set(ref["false_visible_sources"])
                    )
                    row["quality_delta"] = changed
                    row["paired_bootstrap_95"] = bootstrap(ref, raw)
                    if words is not None and ref_words is not None:
                        row["same_day_words"] = paired_word_display(ref_words, words)
                report[variant] = row
            all_runs[f"{name}/{group}"] = report
    return all_runs


def host_screen(path, *, same_input=True):
    if not path.is_dir():
        return {}
    summarize = runpy.run_path(str(B5_1))["summarize"]
    results = {}
    raw_results = {}
    reference = None
    for run in sorted(path.iterdir()):
        if not (run / "worker.json").is_file():
            continue
        worker = load_worker(run)
        if worker["status"] != "completed":
            results[run.name] = {"status": worker["status"], "error": worker.get("error")}
            continue
        if reference is None:
            reference = worker
        if same_input:
            matched(reference, worker)
        raw = compact(run, worker, {}, summarize)
        raw_results[run.name] = raw
        results[run.name] = {
            "status": worker["status"],
            "scope": "Host x86_64 replay accuracy; discard concurrent timing",
            "worker_sha256": digest(run / "worker.json"),
            "pcm_sha256": worker["audio"].get("pcm_sha256"),
            "model_sha256": {name: file["sha256"] for name, file in worker["model_files"].items()},
            "scored": score_totals(raw["rows"]),
            "track_score": score_summary(worker.get("final_transcript_score")),
            "ambiguous_sources": [row["id"] for row in raw["rows"] if row["ambiguous"]],
            "false_visible_sources": raw["false_visible_sources"],
        }
    if (stock := raw_results.get("stock")) is not None:
        for variant, raw in raw_results.items():
            if variant != "stock":
                results[variant]["quality_delta"] = differences(stock, raw)
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("host", type=Path)
    cli.add_argument("corpus", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    write_json(
        args.output,
        {
            "corpus": json.loads((args.corpus / "corpus.json").read_text()),
            "training": {
                path.parent.name: {
                    "config": json.loads((path.parent / "config.json").read_text()),
                    "curve": read_jsonl(path),
                }
                for path in sorted(args.host.glob("*/curve.jsonl"))
            },
            "exports": {
                path.parent.name: json.loads(path.read_text())
                for path in sorted(args.host.glob("*-export-*/export.json"))
            },
            "host_precision": host_screen(args.host / "host-pilot"),
            "host_penalty": host_screen(args.host / "host-penalty"),
            "host_negative": host_screen(args.host / "host-negative", same_input=False),
            "host_l2": {
                suite: host_screen(args.host / "host-l2" / suite)
                for suite in ("endpoint", "low-volume", "silence")
            },
            "rp5_encoder_profiles": {
                p.name: {k: v for k, v in profile_timings(p).items() if k != "hypothesis"}
                for p in sorted((args.archive / "encoder").glob("long1-profile-100-*"))
                if (p / "profile.json").is_file()
                and json.loads((p / "profile.json").read_text())["status"] == "completed"
            },
            "rp5": collect(args.archive),
        },
    )


if __name__ == "__main__":
    main()
