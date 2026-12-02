"""Build the B10-C comparison from SHA-verified RP5 records."""

import argparse
import json
import re
from pathlib import Path

from edge_asr.artifacts import digest, read_jsonl
from experiments.zipformer_b6b.report import profile
from experiments.zipformer_b10a.report import E0, pair
from experiments.zipformer_b10b.report import residency


def read(path):
    return json.loads(path.read_text())


def operator_runs(root):
    return {p.stem: read(p) for p in sorted(root.glob("bench-*.json"))}


def samples(path):
    patterns = {
        "dot": "MlasGemmU8X8KernelUdot",
        "q2_dot": "b10c::PackedWeights::multiply",
        "weight_packing": "MlasGemmQuantCopyPackB<MLAS_GEMM_U8X8_KERNEL_UDOT>",
        "activation_packing": "MlasGemmQuantCopyPackA<MLAS_GEMM_U8X8_KERNEL_UDOT>",
        "packed_operation": "MlasGemmQuantPackedOperation<MLAS_GEMM_U8X8_KERNEL_UDOT>",
        "allocation": "[.] malloc ",
        "exp": "onnxruntime::functors::Exp<float>::operator()",
        "log": "onnxruntime::functors::Log<float>",
    }
    output = {key: [] for key in patterns}
    for line in path.read_text().splitlines():
        match = re.match(r"\s*(\d+\.\d+)%\s+(\d+)\s+", line)
        if not match:
            continue
        for label, symbol in patterns.items():
            if symbol in line:
                output[label].append({"cycle_pct": float(match[1]), "samples": int(match[2])})
    return output


def thread_cpu(run):
    worker = read(run / "profile.json")
    start = worker["telemetry"]["t0_monotonic_ns"] / 1e9
    elapsed = worker["telemetry"]["replay_elapsed_s"]
    points = [
        row
        for row in read_jsonl(run / "threads.jsonl")
        if start <= row.get("at_monotonic_s", 0) <= start + elapsed
    ]
    if len(points) < 2:
        return None
    first, last = points[0], points[-1]
    common = set(first["threads"]) & set(last["threads"])
    return {
        "scope": "common_observed_TIDs_during_input_and_drain",
        "span_s": last["at_monotonic_s"] - first["at_monotonic_s"],
        "cpu_s_by_tid": {
            tid: (last["threads"][tid]["cpu_ticks"] - first["threads"][tid]["cpu_ticks"])
            / last["clock_ticks_per_second"]
            for tid in sorted(common)
            if first["threads"][tid]["start_ticks"] == last["threads"][tid]["start_ticks"]
        },
    }


def checked_pair(root, prefix, gains, annotation=None):
    runs = [root / f"{prefix}-{label}" for label in ("stock", "q2")]
    comparison = pair(runs, gains, annotation=annotation, graph=True)
    comparison["independent_variable"] = "saved_optimized_encoder_with_25_q2_projections"
    return comparison


def pmu_run(path, arm):
    return {
        "scope": f"{arm} process from init through 24s input and EOF, user-space events",
        "counters": (path / "counters.csv").read_text().splitlines(),
        "symbols": samples(path / "symbols.txt"),
        "thread_cpu": thread_cpu(path / "record"),
        "raw_perf_sha256": digest(path / "cycles.data"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    originals = [args.root / f"zipformer-b10c-20261202-{stage:02}" for stage in range(1, 9)]
    micro1, micro2, first_screen, pmu, screen, replay, pss, q2_pmu = [p / "rp5" for p in originals]
    gains = {row["id"]: row["gain_db"] for row in read_jsonl(E0 / "low-volume.jsonl")}
    result = {
        "schema_version": 1,
        "baseline": "6934509",
        "capture": read(micro1 / "capture.json"),
        "activation_sources": read(micro1 / "features/features.json"),
        "operator_screen": [operator_runs(p) for p in (micro1, micro2)],
        "operator_candidate": read(originals[2] / "host/encoder/candidate.json"),
        "measurement_conditions": {
            path.name: [f.read_text().splitlines() for f in sorted(path.glob("*before.txt"))]
            for path in (micro1, micro2)
        },
        "encoder_compare": [
            json.loads((first_screen / "encoder-compare.json").read_text().splitlines()[0]),
            read(screen / "encoder-compare.json"),
        ],
        "host_encoder_compare": read(originals[2] / "host/encoder-compare.json"),
        "pmu": {"stock": pmu_run(pmu, "V1")},
        "failed_prescreen": {
            "inference_completed": True,
            "reason": "guard restoration text followed the timing JSON",
            "preserved": first_screen.parent.name,
        },
        "profiles": {
            p.name: profile(p)
            for p in sorted(screen.glob("long1-profile-*"))
            if (p / "profile.json").is_file()
        },
        "pairs": {"smoke": checked_pair(screen, "smoke-fast", gains)},
        "raw_archives": [
            {
                "run": path.name,
                "verified_files": len((path / "rp5-SHA256-verified.log").read_text().splitlines()),
                "sha256_manifest": digest(path / "rp5-SHA256SUMS"),
            }
            for path in originals
            if (path / "rp5-SHA256-verified.log").is_file()
        ],
    }
    if (q2_pmu / "symbols.txt").is_file():
        result["pmu"]["q2"] = pmu_run(q2_pmu, "Q2")
    for corpus in ("pilot", "low-volume", "onset", "silence", "endpoint", "cv24"):
        if (replay / f"{corpus}-fast-q2/worker.json").is_file():
            result["pairs"][corpus] = checked_pair(replay, f"{corpus}-fast", gains)
    if (replay / "paired-paced-q2/worker.json").is_file():
        result["pairs"]["paired_paced"] = checked_pair(
            replay, "paired-paced", gains, annotation=E0 / "natural-extra.jsonl"
        )
        result["paced_pss"] = {
            arm: residency(
                pss / f"{arm}-pss.jsonl", read(replay / f"paired-paced-{arm}/worker.json")
            )
            for arm in ("stock", "q2")
        }
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
