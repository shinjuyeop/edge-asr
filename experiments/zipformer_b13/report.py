"""Compare complete RP5 runs and keep paired uncertainty and utterance regressions."""

import argparse
import json
import random
from pathlib import Path

from edge_asr.artifacts import digest, read_jsonl, write_json
from edge_asr.viewer.boundary_errors import paired_word_display
from experiments.zipformer_b5_2.compare import compare
from experiments.zipformer_b10a.report import E0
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


def collect(archive):
    all_runs = {}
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
        for group, entries in groups.items():
            report = {}
            baseline = entries.get("stock")
            for variant, ((worker, metrics, raw, words), receipt) in entries.items():
                row = {**metrics, "receipt_sha256": receipt}
                if raw:
                    row["scored"] = score_totals(raw["rows"])
                if baseline and baseline[0][2] and raw:
                    (base, _, ref, ref_words), _ = baseline
                    matched(base, worker)
                    changed = compare(ref, raw)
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
            all_runs[f"{folder.name}/{group}"] = report
    return all_runs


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
            "rp5": collect(args.archive),
        },
    )


if __name__ == "__main__":
    main()
