"""Assemble the V1.1 receipts and three disjoint RP5 measurement scopes."""

import argparse
import json
from pathlib import Path

from edge_asr.artifacts import digest, read_json, read_jsonl
from edge_asr.captions.sidecar import iter_caption_events
from edge_asr.metrics import distribution
from edge_asr.tools.reports import stream_parity
from edge_asr.viewer.continuity import continuity
from experiments.zipformer_b6b.report import profile, replay
from experiments.zipformer_b10a.report import E0, captions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="Host archive with rp5/ and SHA-256 manifests")
    parser.add_argument("--engine-run", default="engines")
    parser.add_argument("--live-archive", type=Path, help="SHA-verified Studio live archive")
    parser.add_argument(
        "--ort-role-trace", type=Path, help="Separate SHA-verified role trace archive"
    )
    parser.add_argument(
        "--executorch-result",
        action="append",
        default=[],
        type=Path,
        help="Host PTE compatibility result (repeat for each quantization granularity)",
    )
    args = parser.parse_args()
    root = args.raw
    rp5 = root / "rp5"
    engines = rp5 / args.engine_run
    gains = {r["id"]: r["gain_db"] for r in read_jsonl(E0 / "low-volume.jsonl")}
    paired = E0 / "natural-extra.jsonl"
    paced = {}
    for dataset in ("pilot", "long5", "paired"):
        path = rp5 / f"{dataset}-paced-v11"
        worker = read_json(path / "worker.json")
        requested = worker["caption_display"]
        if (
            requested["sidecar_encoding"] != "partial_prefix_v1"
            or requested["partial_spacing"]["policy"] != "0.5"
        ):
            raise ValueError(f"Saved display policy differs from V1.1: {path}")
        values, _, words = replay(path, worker, gains, paired if dataset == "paired" else None)
        sidecar = path / "captions.jsonl"
        full_bytes = sum(
            len((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode())
            for row in iter_caption_events(sidecar)
        )
        paced[dataset] = {
            **values,
            "captions": captions(path, worker),
            "first_four_s": continuity(worker, read_jsonl(path / "jobs.jsonl"))[
                "meaningful_four_s"
            ],
            "model_load": worker["model_load"],
            "caption_log_bytes": sidecar.stat().st_size,
            "caption_log_full_rows_equivalent_bytes": full_bytes,
            "raw_log_bytes": (path / "jobs.jsonl").stat().st_size,
        }
        if words:
            paced[dataset]["annotated_word_delay_s"] = distribution(
                [row["delay_s"] for row in words["observations"]], include_p99=True
            )
    references = {
        "paired": ("zipformer-b10c-20261202-06", "paired-paced-stock"),
        "long5": ("zipformer-b10a-20261202-01", "long5-paced-live-spacing"),
    }
    parity = {}
    for dataset, (run, record) in references.items():
        source = root.parent / run / "rp5" / record
        if source.is_dir():
            parity[dataset] = stream_parity.compare(
                [source, rp5 / f"{dataset}-paced-v11"], pacing_modes=("realtime", "realtime")
            )
    result = {
        "schema_version": 1,
        "release": "Edge ASR V1.1",
        "baseline_commit": (rp5 / "baseline-commit.txt").read_text().strip(),
        "release_config": "configs/listener_zipformer_cpu_efficient_blank025.toml",
        "engine_environment": (engines / "environment.txt").read_text().splitlines(),
        "engine_restore": (engines / "restored.txt").read_text().splitlines(),
        "decision": "maintain_deployed_ort_1.28.2_as_v1.1",
        "full_asr_candidate_integration": "stopped_at_ffn_and_stack_gates",
        "rp5_archive": {
            "id": root.name,
            "files": len((root / "rp5-SHA256-verified.log").read_text().splitlines()),
            "sha256_manifest_sha256": digest(root / "rp5-SHA256SUMS"),
        },
        "model_boundaries": read_json(root / "host/arm/graphs/assets.json"),
        "host_checkpoint_probe": read_json(root / "host/checkpoint.json"),
        "isolated_asset_bytes": {
            "stack_onnx": (root / "host/arm/graphs/stack4.onnx").stat().st_size,
            "stack_ort": (engines / "taps/stack4.ort").stat().st_size,
            "ffn_executable_with_static_xnnpack": (root / "host/arm/ffn").stat().st_size,
        },
        "feature_sources": {
            key: read_json(engines / "features" / name)
            for key, name in (("b10c", "b10c-features.json"), ("long5", "features.json"))
        },
        "paced_v11": paced,
        "saved_stream_parity": parity,
        "unpaced_profiles": {
            p.parent.name: profile(p.parent)
            for p in sorted(rp5.glob("long1-profile-*/profile.json"))
        },
        "stack": read_json(engines / "stack.json"),
        "ffn": {
            p.stem: read_json(p)
            for label in ("xnn", "ort")
            for p in sorted(engines.glob(f"{label}-*.json"))
        },
        "pmu_separate_process": {
            p.stem: p.read_text().splitlines() for p in sorted(engines.glob("pmu-*.csv"))
        },
        "board_conditions": {
            p.stem: p.read_text().splitlines()
            for suffix in ("before", "after")
            for p in sorted(engines.glob(f"*-{suffix}.txt"))
        },
        "pnnx": {
            "release": "20261020",
            "ffn_log_sha256": digest(root / "host/ncnn-final/ffn.log"),
            "unsupported_ops": [
                line.removeprefix("todo ")
                for line in (root / "host/ncnn-final/ffn.log").read_text().splitlines()
                if line.startswith("todo ")
            ],
            "native_load_log": (root / "host/ncnn-final/runtime-load.log").read_text().splitlines(),
        },
    }
    if args.ort_role_trace:
        trace = args.ort_role_trace
        result["ort_role_trace"] = {
            "scope": "separate run with ORT C API tracing",
            "profile": profile(trace / "rp5/long1-profile-v11-5s-ort-roles"),
            "files_verified": len((trace / "rp5-SHA256-verified.log").read_text().splitlines()),
            "manifest_sha256": digest(trace / "rp5-SHA256SUMS"),
        }
    if args.executorch_result:
        experiments = [read_json(path) for path in args.executorch_result]
        result["host_executorch"] = {row["weight_granularity"]: row for row in experiments}
    if args.live_archive:
        live = args.live_archive
        worker = read_json(live / "rp5/worker.json")
        result["studio"] = {
            "replay_browser": read_json(root / "host/browser/replay.json"),
            "live_browser": read_json(root / "host/browser/live.json"),
            "live_worker_sha256": digest(live / "rp5/worker.json"),
            "live_manifest_sha256": digest(live / "rp5-SHA256SUMS"),
            "live_files_verified": len((live / "rp5-SHA256-verified.log").read_text().splitlines()),
            "live_status": worker["status"],
        }
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
