"""Report E0 metrics against same-day stock and retain per-utterance regressions."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from edge_asr.artifacts import digest, read_jsonl, write_json
from edge_asr.viewer.boundary_errors import paired_word_display
from experiments.zipformer_b5_2.compare import compare
from experiments.zipformer_b10a.report import E0
from experiments.zipformer_b12a.report import profile_timings
from experiments.zipformer_b12b.report import matched, run_metrics


def encoder_operators(path):
    result = defaultdict(lambda: {"names": set(), "calls": 0, "event_us": 0})
    for trace in sorted(path.glob("node-2_*.json")):
        for event in json.loads(trace.read_text()):
            if event.get("cat") != "Node" or not (op := event.get("args", {}).get("op_name")):
                continue
            row = result[op]
            row["names"].add(event["name"])
            row["calls"] += 1
            row["event_us"] += event["dur"]
    return {op: {**row, "names": len(row["names"])} for op, row in sorted(result.items())}


def score_totals(rows):
    scores = [row["score"] for row in rows if row["score"] is not None]
    result = {
        key: sum(score[key] for score in scores)
        for key in ("reference_characters", "errors", "substitutions", "insertions", "deletions")
    }
    result["sources"] = len(scores)
    result["cer"] = (
        result["errors"] / result["reference_characters"]
        if result["reference_characters"]
        else None
    )
    return result


def replay(root, gains, independent=None):
    runs = defaultdict(dict)
    for folder in sorted(root.glob("*/")):
        for run in sorted(folder.glob("*-100-*")):
            if not (run / "execution.json").is_file():
                continue
            suite_mode, variant = run.name.split("-100-", 1)
            record = {"run": str(run.relative_to(root)), "sha256": digest(run / "execution.json")}
            if not (run / "worker.json").is_file():
                record.update(
                    {"worker": None, "stats": {"status": "no_worker"}, "raw": None, "words": None}
                )
            else:
                annotation = (
                    independent
                    if suite_mode.startswith("independent-")
                    else E0 / "natural-extra.jsonl"
                )
                worker, stats, raw, words = run_metrics(run, gains, annotation)
                record.update({"worker": worker, "stats": stats, "raw": raw, "words": words})
            runs[f"{folder.name}/{suite_mode}"][variant] = record
    summary = {}
    for group, variants in runs.items():
        suite_mode = group.split("/", 1)[1]
        other_stocks = [
            cases["stock"]
            for key, cases in runs.items()
            if key.endswith("/" + suite_mode) and "stock" in cases
        ]
        base = variants.get("stock") or next(iter(other_stocks), None)
        summary[group] = {}
        for name, row in variants.items():
            result = {"run": row["run"], "receipt_sha256": row["sha256"], **row["stats"]}
            if row["worker"] and (load := row["worker"].get("model_load")):
                result["engine_load"] = {
                    "elapsed_s": load["elapsed_s"],
                    "process_cpu_s": load["process_cpu_s"],
                    "rss_observed_max_mib": load["resources"].get("rss_observed_max_mib"),
                }
            if row["raw"]:
                result["scored"] = score_totals(row["raw"]["rows"])
            if base and base["raw"] and row["raw"]:
                matched(base["worker"], row["worker"])
                base_config, candidate_config = (
                    {k: v for k, v in item["worker"]["config"]["model"].items() if k != "encoder"}
                    for item in (base, row)
                )
                if base_config != candidate_config:
                    raise ValueError(f"Non-encoder setting changed: {group}/{name}")
                result["baseline_run"] = base["run"]
                before = {
                    k: v["sha256"]
                    for k, v in base["worker"]["model_files"].items()
                    if k != "encoder"
                }
                after = {
                    k: v["sha256"]
                    for k, v in row["worker"]["model_files"].items()
                    if k != "encoder"
                }
                if before != after:
                    raise ValueError(f"Extra model component changed: {group}/{name}")
                quality = compare(base["raw"], row["raw"])
                pairs = [
                    (left, right)
                    for left, right in zip(base["raw"]["rows"], row["raw"]["rows"], strict=True)
                    if left["id"] == right["id"]
                    and left["score"] is not None
                    and right["score"] is not None
                ]
                quality["paired_scored"] = {
                    "stock": score_totals([left for left, _ in pairs]),
                    "candidate": score_totals([right for _, right in pairs]),
                }
                quality["new_serious_onset"] = [
                    r["id"]
                    for r in quality["changed"]
                    if r["leading_deletions"][1] >= 3
                    and r["leading_deletions"][1] > r["leading_deletions"][0]
                ]
                quality["new_false_visible"] = sorted(
                    set(row["raw"]["false_visible_sources"])
                    - set(base["raw"]["false_visible_sources"])
                )
                result["quality_delta"] = quality
                if base["words"] is not None and row["words"] is not None:
                    result["same_day_words"] = paired_word_display(base["words"], row["words"])
            summary[group][name] = result
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--independent", type=Path)
    cli.add_argument("--host", type=Path, help="calibration and conversion receipts")
    args = cli.parse_args()
    gains = {r["id"]: r["gain_db"] for r in read_jsonl(E0 / "low-volume.jsonl")}
    micro = {}
    for path in sorted((args.archive / "micro").glob("*.json")):
        if path.name.endswith("_") or "_2026-" in path.name:
            continue
        if not path.stat().st_size:
            continue
        micro[path.stem] = json.loads(path.read_text())
    profiles = {
        str(p.parent.relative_to(args.archive)): profile_timings(p.parent)
        for p in sorted(args.archive.glob("*/*/profile.json"))
        if json.loads(p.read_text())["status"] == "completed"
    }
    payload = {
        "replay": replay(args.archive, gains, args.independent),
        "micro": micro,
        "profiles": profiles,
        "encoder_node_events": {
            name: encoder_operators(args.archive / name)
            for name in profiles
            if name.startswith("ort-nodes/")
        },
    }
    if args.host:
        payload["calibration"] = json.loads((args.host / "ranges.json").read_text())
        payload["assets"] = {
            p.stem: json.loads(p.read_text())
            for folder in ("models", "expanded", "sensitivity")
            for p in sorted((args.host / folder).glob("*.json"))
        }
    write_json(args.output, payload)


if __name__ == "__main__":
    main()
