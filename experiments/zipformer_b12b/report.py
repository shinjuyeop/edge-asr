"""Summarize matched clock, quality and streaming measurements from verified RP5 archives."""

import argparse
import json
from pathlib import Path

from edge_asr.artifacts import digest, iter_jsonl, read_json
from edge_asr.tools.reports.stream_parity import compare as compare_stream
from edge_asr.viewer.boundary_errors import paired_word_display
from experiments.zipformer_b5_2.compare import compare as compare_quality
from experiments.zipformer_b10a.report import E0
from experiments.zipformer_b12a.report import timing, view

CLOCKS = (1500000, 1800000, 2100000, 2400000)


def run_metrics(path, gains, annotation=None):
    worker = read_json(path / "worker.json")
    if worker["status"] != "completed":
        return worker, {"status": worker["status"], "error": worker.get("error")}, None, None
    worker, stats, raw, words = view(path, gains, annotation)
    guard = read_json(path / "execution.json")
    stats.update(
        status=worker["status"],
        start_cpu_khz=guard["before"].get("cpu0_freq_khz"),
        start_temp_c=guard["before"]["temperature_mc"] / 1000,
        gain=worker.get("input_gain", {}).get("policy"),
        config=worker["config"]["model"],
        observed={
            "sources": [
                {
                    "id": row["id"],
                    "ambiguous": row["ambiguous"],
                    "score": row["score"],
                    "native_body": row["native_body_observed"],
                }
                for row in raw["rows"]
            ],
        },
    )
    start = worker["telemetry"]["t0_monotonic_ns"] / 1e9
    end = start + worker["telemetry"]["replay_elapsed_s"]
    thermal = [
        row for row in iter_jsonl(path / "thermal.jsonl") if start <= row["monotonic_s"] <= end
    ]
    stats["fan_rpm"] = timing([r["fan_rpm"] for r in thermal if r.get("fan_rpm") is not None])
    pss = path.parent / f"{path.name}.pss.jsonl"
    if pss.is_file():
        adc = [
            r["pmic_adc"]
            for r in iter_jsonl(pss)
            if start <= r["monotonic_s"] <= end and r.get("pmic_adc")
        ]
        stats["pmic_adc"] = {
            "scope": "board core rail approximation; not input or process power",
            "core_watts": timing(
                [
                    r["VDD_CORE_A"] * r["VDD_CORE_V"]
                    for r in adc
                    if {"VDD_CORE_A", "VDD_CORE_V"} <= r.keys()
                ]
            ),
            "input_5v_volts": timing([r["EXT5V_V"] for r in adc if "EXT5V_V" in r]),
        }
    return worker, stats, raw, words


def matched(base, current):
    keys = ("audio", "sources", "input_manifest_sha256", "input_pacing", "warmup_input")
    if any(base[k] != current[k] for k in keys):
        raise ValueError("PCM, manifest, pacing or warmup mismatch")


def clock_table(path, gains, annotation):
    reports = {}
    baseline = None
    for cap in CLOCKS:
        paced = path / f"paired-paced-100-{cap}"
        fast = path / f"paired-fast-100-{cap}"
        worker, metrics, _, words = run_metrics(paced, gains, annotation)
        _, speed, _, _ = run_metrics(fast, gains)
        if baseline is None:
            baseline = worker, paced, words
        matched(baseline[0], worker)
        reports[str(cap)] = {
            "cpu_max_khz": cap,
            "paced": metrics,
            "fast": speed,
            "same_day_words": paired_word_display(baseline[2], words),
            "parity": compare_stream((baseline[1], paced), pacing_modes=("realtime", "realtime")),
        }
    return reports


def quality_table(path, gains, annotation, *, reference=None):
    all_runs = {}
    data = {}
    annotation = annotation if reference else None
    for run in sorted(path.iterdir()):
        if (run / "worker.json").is_file():
            data[run.name] = run_metrics(run, gains, annotation)
            all_runs[run.name] = data[run.name][1]
        elif (run / "execution.json").is_file():
            guard = read_json(run / "execution.json")
            all_runs[run.name] = {"status": guard["status"], "error": guard.get("error")}
    if reference:
        base, _, reference_raw, reference_words = run_metrics(reference, gains, annotation)
        for name, (worker, row, raw, words) in data.items():
            if raw:
                matched(base, worker)
                row["same_day_words"] = paired_word_display(reference_words, words)
                row["quality_delta"] = compare_quality(reference_raw, raw)
    else:
        for suite in ("smoke", "pilot", "onset", "low-volume", "silence"):
            for model, control in (("m174-160", "m174-320"), ("m72-160", "m72-320")):
                baseline = data.get(f"{suite}-fast-100-{control}")
                if not baseline or not baseline[2]:
                    continue
                for name, (worker, row, raw, _) in data.items():
                    if name.startswith(f"{suite}-fast-100-{model}") and raw:
                        matched(baseline[0], worker)
                        row["quality_delta"] = compare_quality(baseline[2], raw)
    return all_runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clock_archive", type=Path)
    parser.add_argument("--quality", type=Path)
    parser.add_argument("--paced", type=Path)
    parser.add_argument("--additional-fast", type=Path)
    parser.add_argument("--onset-logits", type=Path)
    parser.add_argument("--onset-logits-fp32", type=Path)
    parser.add_argument("--model-assets", type=Path)
    args = parser.parse_args()

    gains = {r["id"]: r["gain_db"] for r in iter_jsonl(E0 / "low-volume.jsonl")}
    annotation = E0 / "natural-extra.jsonl"
    archive = [p for p in (args.clock_archive, args.quality, args.paced, args.additional_fast) if p]
    result = {
        "schema_version": 1,
        "clocks": clock_table(args.clock_archive, gains, annotation),
        "archives": [
            {
                "id": p.parent.name,
                "manifest_sha256": digest(p.parent / "rp5-SHA256SUMS"),
                "verified_files": len(
                    (p.parent / "rp5-SHA256-verified.log").read_text().splitlines()
                ),
            }
            for p in archive
        ],
    }
    if args.quality:
        result["quality"] = quality_table(args.quality, gains, annotation)
    if args.additional_fast:
        result["additional_fast"] = quality_table(args.additional_fast, gains, annotation)
    if args.paced:
        base = args.clock_archive / "paired-paced-100-1500000"
        result["candidates_paced"] = quality_table(args.paced, gains, annotation, reference=base)
    if args.onset_logits:
        result["host_onset_logits"] = read_json(args.onset_logits)
    if args.onset_logits_fp32:
        result["host_onset_logits_fp32_encoder"] = read_json(args.onset_logits_fp32)
    if args.model_assets:
        result["model_assets"] = read_json(args.model_assets)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
