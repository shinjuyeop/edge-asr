"""B15~B18 Host 결과와 기존 RP5 영수증을 검산해 단계별 요약을 만든다."""

import argparse
import hashlib
import json
import wave
from collections import Counter
from pathlib import Path

from edge_asr.artifacts import digest, iter_jsonl, write_json
from edge_asr.captions.sidecar import iter_caption_events
from edge_asr.metrics import distribution
from experiments.zipformer_b15.prefix import inspect

OLD = Path("results/optimization/zipformer-b14-20261204-01")
B15 = Path("results/optimization/zipformer-b15-20261204-01/host")
B16 = Path("results/optimization/zipformer-b16-20261204-01")
FREEZE = Path("data/evaluation/zipformer-b15-20261204-01")
TAG = "edge-asr-v1.2"
MODELS = Path("experiments/zipformer_b16/model.sha256")


def read(path):
    return json.loads(path.read_bytes())


def sums(root, listing):
    rows = listing.read_text().splitlines()
    for line in rows:
        expected, relative = line.split(maxsplit=1)
        if digest(root / relative) != expected:
            raise ValueError(relative)
    return len(rows)


def score(run):
    worker = read(run / "worker.json")
    if worker["status"] != "completed":
        raise ValueError(run)
    edit = worker.get("final_transcript_score") or {}
    return {
        **{
            k: edit.get(k)
            for k in ("errors", "substitutions", "insertions", "deletions", "reference_characters")
        },
        "worker_sha256": digest(run / "worker.json"),
        "finals": worker["final_count"],
        "partials": worker["partial_count"],
        "failed_calls": worker["failed_calls"],
        "drops": worker["telemetry"].get("dropped_chunks"),
    }


def accuracy():
    manifest = FREEZE / "manifest.jsonl"
    freeze = read(FREEZE / "freeze.json")
    if digest(manifest) != freeze["manifest_sha256"]:
        raise ValueError(manifest)

    frozen = []
    for row in iter_jsonl(manifest):
        path = Path(row["audio_path"])
        with wave.open(str(path)) as wav:
            pcm = hashlib.sha256(wav.readframes(wav.getnframes())).hexdigest()
        if digest(path) != row["audio_sha256"] or pcm != row["pcm16_sha256"]:
            raise ValueError(path)
        frozen.append(
            {
                k: row[k]
                for k in (
                    "id",
                    "sentence_id",
                    "source_audio_sha256",
                    "pcm16_sha256",
                    "gender",
                    "frames",
                )
            }
        )
    noise = B15 / "noise-02"
    return {
        "status": "host_screening_only",
        "context": read(B15 / "context/summary.json"),
        "input_filter": {
            suite: {arm: score(noise / f"{suite}-{arm}") for arm in ("original", "hp60")}
            for suite in ("pilot", "onset", "low-volume", "silence", "mixture")
        },
        "display_prefix_existing_paced": {
            suite: inspect(next((OLD / "rp5" / suite).glob("*80-integrated/jobs.jsonl")))
            for suite in ("integrated-paired", "independent", "integrated-stress")
        },
        "holdout": {**freeze, "license": "CC-BY-4.0", "tested": False, "recordings": frozen},
    }


def stability():
    old = OLD / "rp5/integrated-stress"
    run = old / "stress-paced-80-integrated"
    w = read(run / "worker.json")
    t0 = w["telemetry"]["t0_monotonic_ns"] / 1e9
    samples = list(iter_jsonl(old / (run.name + ".pss.jsonl")))
    windows = {}
    for begin in (0, 600, 1200, 1800):
        rows = [
            s
            for s in samples
            if begin <= s["monotonic_s"] - t0 < min(begin + 600, w["audio"]["duration_s"])
        ]
        if rows:
            windows[begin] = {
                k: distribution([s[k] / 1024 for s in rows])
                for k in ("Pss_kib", "Rss_kib", "Pss_Anon_kib", "Pss_File_kib")
            }
    inputs = {}
    for size in ("", "-3600", "-10800"):
        arms = [read(B16 / f"input{size}-{arm}.json") for arm in ("v12", "candidate")]
        for k in ("audio", "manifest_sha256", "coordinates"):
            if arms[0][k] != arms[1][k]:
                raise ValueError(f"input mismatch: {k}")
        inputs[str(arms[0]["audio"]["duration_s"])] = {
            "audio": arms[0]["audio"],
            "manifest_sha256": arms[0]["manifest_sha256"],
            "sources": len(arms[0]["coordinates"]),
            **{
                a: {k: r[k] for k in ("max_rss_mib", "elapsed_s")}
                for a, r in zip(("v12", "candidate"), arms)
            },
        }
    paired = {}
    for arm in ("v12", "candidate"):
        root = B16 / f"paired-{arm}-paced"
        worker = read(root / "worker.json")
        paired[arm] = {
            **score(root),
            "pcm": worker["audio"]["sha256"],
            "native_sha256": digest(root / "native-tokens.jsonl"),
            "native_events": sum(1 for _ in iter_jsonl(root / "native-tokens.jsonl")),
            "kiwi_finals": [
                r["hypothesis"]
                for r in iter_caption_events(root / "captions.jsonl")
                if r["kind"] == "final"
            ],
            "load_asr_s": worker["model_load"]["elapsed_s"],
            "load_kiwi_s": worker["caption_display"]["load_s"],
        }
    for k in ("pcm", "native_sha256", "kiwi_finals", "finals", "errors"):
        if paired["v12"][k] != paired["candidate"][k]:
            raise ValueError(f"native/표시 동등성 실패: {k}")
    for r in paired.values():
        del r["kiwi_finals"]
    viewer = {a: read(B16 / f"viewer-{a}.json") for a in ("v12", "candidate")}
    if viewer["v12"]["response_events_sha256"] != viewer["candidate"]["response_events_sha256"]:
        raise ValueError("cursor mismatch")
    return {
        "status": "rp5_soak_pending",
        "host_input_preparation": inputs,
        "host_paced_paired": paired,
        "host_studio_paging_rejected": viewer,
        "rp5_b14_archived": {
            "worker_sha256": digest(run / "worker.json"),
            "ten_minute_mib": windows,
            "decode_5min_s": w["partial_scheduler"]["decode_5min_s"],
            "asr_load_s": w["model_load"]["elapsed_s"],
            "kiwi_load_s": w["caption_display"]["load_s"],
            "replay_cpu_s": w["telemetry"]["replay_process_cpu_s"],
        },
        "rp5_new_1h": None,
        "rp5_new_3h": None,
        "stress_inputs": read(B16 / "inputs/recipe.json"),
    }


def hardware():
    clocks = read(Path("results/summaries/zipformer-b12b-20261204.json"))["clocks"]
    return {
        "status": "minimum_unmeasured",
        "scope": "archived B12-B V1.1; 92.943s paced",
        "clock_history": {
            k: {
                j: r["paced"][j]
                for j in (
                    "pcm_sha256",
                    "audio_s",
                    "cpu_pct_4core",
                    "decode_ms",
                    "dropped_chunks",
                    "backlog_end_audio_s",
                )
            }
            for k, r in clocks.items()
        },
        "new_v12_clock_core_memory_tests": [],
        "actual_rp4_rp3": None,
    }


def deployed_representative():
    run = "ba08cc95cfad3098"
    path = Path(f"results/optimization/zipformer-b18-20261204-01/listener-{run}.json")
    export = read(path)
    sha = digest(path)
    if (
        export["run"] != run
        or export["mode"] != "live"
        or sha != ("aaf670a2690e945c194a8ecf16e374736e8296834c23378fe0c0f531d458967b")
    ):
        raise ValueError(path)
    return {
        "run_id": run,
        "profile": "V1.2",
        "source": "8765 Studio 라이브 완료 화면의 반올림된 수치",
        "browser_observation_sha256": sha,
        "browser_observations_by_type": dict(Counter(e["type"] for e in export["observations"])),
        "dataset": "띄어쓰기 비교 5개",
        "audio_display_seconds": 92.94,
        "reference_characters": 458,
        "substitutions": 9,
        "deletions": 8,
        "insertions": 2,
        "cer_percent": 4.15,
        "drops": 0,
        "failed_calls": 0,
        "first_display_s": {"observed": 5, "p50": 0.99, "p95": 2.15},
        "four_character_display_s": {"observed": 4, "p50": 1.60, "p95": 2.47},
        "file_end_to_final_p95_s": 1.98,
        "per_source_max_update_gap_s": [2.15, 0.93, 0.94, 1.88, 1.60],
        "rp5_raw_files_recovered": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    names = ("b15", "b16", "b17", "b18")
    checks = {}
    evidence = read(Path("results/summaries/zipformer-b14-20261204.json"))["receipts"]
    for group, receipt in evidence.items():
        listing = OLD / "host" / (group + "-rp5.sha256")
        if digest(listing) != receipt["sha256"]:
            raise ValueError(listing)
        root = OLD / "rp5"
        if group == "browser-live":
            root = root / group
        checks[group] = sums(root, listing)
        if checks[group] != receipt["count"]:
            raise ValueError(group)
    final = {
        "status": "retain_v1.2",
        "baseline_commit": "eee69db",
        "tag": TAG,
        "new_release": None,
        "verified_host_model_files": sums(Path("."), MODELS),
        "archive_verified_files": checks,
        "deployed_rp5_live": {
            "profile": "V1.2",
            "sample": "kss-train-01023",
            "reference_characters": 3,
            "errors": 0,
            "dropped_chunks": 0,
            "failed_calls": 0,
            "observed_first_text_s": 1.19,
            "studio_port": 8765,
            "paired_version_replay": ["V1.2", "V1.1"],
            "raw_and_kiwi_toggled": True,
            "archived_playback": "30:28",
        },
        "deployed_rp5_representative": deployed_representative(),
        "new_rp5_paired_baseline_candidate": None,
        "physical_output_delay": None,
    }
    for name, report in zip(names, (accuracy(), stability(), hardware(), final), strict=True):
        write_json(args.output / f"zipformer-{name}-20261204.json", report)


if __name__ == "__main__":
    main()
