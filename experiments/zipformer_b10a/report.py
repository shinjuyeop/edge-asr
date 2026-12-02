"""회수한 RP5 프로파일·출력 동등성·Kiwi 표시 사건을 한 JSON으로 묶는다."""

import argparse
import json
from pathlib import Path

from edge_asr.artifacts import digest, read_jsonl
from edge_asr.captions.incremental import skeleton
from edge_asr.captions.sidecar import iter_caption_events
from edge_asr.tools.reports import stream_parity
from edge_asr.viewer.boundary_errors import paired_word_display
from experiments.zipformer_b5_2.compare import compare as compare_quality
from experiments.zipformer_b6b.report import profile, replay

E0 = Path("data/evaluation/zipformer-e0-20261130-01")
GRAPH_DATA = ("smoke", "pilot", "endpoint", "low-volume", "silence", "onset")


def read(path):
    return json.loads(path.read_text())


def captions(path, worker):
    sidecar = path / "captions.jsonl"
    if not sidecar.exists():
        return worker.get("caption_display")
    raw = {
        (row["segment_id"], row["job_id"], row["revision"]): row
        for row in read_jsonl(path / "jobs.jsonl")
        if row["type"] == "result"
    }
    events = list(iter_caption_events(sidecar))
    partial = [row for row in events if row.get("kind") == "partial"]
    recent_finals = [
        row for row in events if row.get("kind") == "final" and row.get("spacing_scope") == "recent"
    ]
    for row in (*partial, *recent_finals):
        original = raw[row["segment_id"], row["job_id"], row["revision"]]
        if (
            skeleton(row["hypothesis"]) != skeleton(original["hypothesis"])
            or row["kind"] != original["kind"]
            or row["raw_published_s"] != original["published_s"]
            or not 0 <= row["published_s"] - original["published_s"] <= 0.2000001
        ):
            raise ValueError(f"표시 원문 또는 발행 시각 계약 위반: {path}, {row['job_id']}")
    return {
        **worker["caption_display"],
        "sha256": digest(sidecar),
        "verified_partial_events": len(partial),
        "verified_recent_finals": len(recent_finals),
        "sample_partial": [
            {
                "raw": raw[row["segment_id"], row["job_id"], row["revision"]]["hypothesis"],
                "display": row["hypothesis"],
                "published_s": row["published_s"],
            }
            for row in partial[:3]
        ],
    }


def pair(paths, gains, *, annotation=None, graph=False):
    rows, details, word = [], [], []
    for path in paths:
        worker = read(path / "worker.json")
        values, raw, words = replay(path, worker, gains, annotation)
        readings = read_jsonl(path / "thermal.jsonl")
        initial = next(
            (row["temperature_mc"] for row in readings if row.get("temperature_mc") is not None),
            None,
        )
        reading = path / "captions.jsonl"
        rows.append(
            {
                "run": path.name,
                **values,
                "guard_initial_c": initial / 1000 if initial is not None else None,
                "raw_jobs_bytes": (path / "jobs.jsonl").stat().st_size,
                "display_log_bytes": reading.stat().st_size if reading.is_file() else 0,
                "display": captions(path, worker),
            }
        )
        details.append(raw)
        word.append(words)
    first, second = details
    ignore = {"encoder"} if graph else set()
    hashes = [
        {key: value for key, value in row["model_sha256"].items() if key not in ignore}
        for row in details
    ]
    models = [
        {key: value for key, value in row["config"].items() if key not in ignore} for row in details
    ]
    if hashes[0] != hashes[1] or models[0] != models[1]:
        raise ValueError(f"고정 가중치·설정 불일치: {paths}")
    proof = stream_parity.compare(paths)
    required = (
        "audio",
        "sources",
        "input_manifest_sha256",
        "input_chunk_ms",
        "warmup_input",
        "runtime",
        "settings",
        "finished",
    )
    if (
        first["pacing"] != second["pacing"]
        or not all(proof["checks"][key] for key in required)
        or not all(row["thermal"]["stream_current_limit_samples"] == 0 for row in rows)
    ):
        raise ValueError(f"비교 조건 또는 실행 상태 불일치: {paths}")
    quality = compare_quality(first, second)
    examples = quality.pop("changed")
    quality["changed_count"] = len(examples)
    quality["examples"] = [
        {
            **row,
            "hypothesis": [text[:140] for text in row["hypothesis"]],
            "reference": row["reference"][:140],
        }
        for row in examples[:4]
    ]
    native_change = None
    if proof["native_tokens"] is False:
        before, after = (read_jsonl(path / "native-tokens.jsonl") for path in paths)
        for lhs, rhs in zip(before, after):
            if lhs != rhs:
                native_change = [
                    {
                        **row,
                        "tokens": row.get("tokens", [])[-12:],
                        "timestamps": row.get("timestamps", [])[-12:],
                    }
                    for row in (lhs, rhs)
                ]
                break
    return {
        "independent_variable": "encoder_graph" if graph else "display_policy",
        "same_encoder_sha256": first["model_sha256"]["encoder"]
        == second["model_sha256"]["encoder"],
        "same_raw_text_and_native_tokens": proof["native_tokens"] is True
        and all(
            proof["checks"][key]
            for key in ("segments", "hypothesis", "events", "final_transcript_score", "coverage")
        ),
        "parity": proof,
        "quality": quality,
        "first_native_difference": native_change,
        "runs": rows,
        "paired_raw_word_delay": paired_word_display(*word) if all(word) else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rp5", type=Path)
    parser.add_argument("--b9", type=Path)
    args = parser.parse_args()
    runs = args.rp5
    gains = {row["id"]: row["gain_db"] for row in read_jsonl(E0 / "low-volume.jsonl")}
    pairs = {}
    for dataset in GRAPH_DATA:
        for mode in ("fast", "paced"):
            suffix = "-r2" if dataset == "smoke" and mode == "fast" else ""
            paths = (
                runs / f"{dataset}-{mode}-v1{suffix}",
                runs / f"{dataset}-{mode}-batch1",
            )
            if all((path / "worker.json").exists() for path in paths):
                pairs[f"graph_{dataset}_{mode}"] = pair(paths, gains, graph=True)
    for dataset in ("paired", "seoul8", "long5"):
        baseline = runs / f"{dataset}-paced-final"
        if not (baseline / "worker.json").exists() and args.b9 is not None:
            baseline = args.b9 / f"{dataset}-edge-paced"
        candidate = runs / f"{dataset}-paced-live-spacing"
        if (baseline / "worker.json").exists() and (candidate / "worker.json").exists():
            annotation = E0 / "natural-extra.jsonl" if dataset == "paired" else E0 / "seoul8.jsonl"
            if dataset == "long5" or not annotation.is_file():
                annotation = None
            pairs[f"spacing_{dataset}_paced"] = pair(
                (baseline, candidate), gains, annotation=annotation
            )
    records = {
        path.parent.name: profile(path.parent)
        for path in sorted(runs.glob("*/profile.json"))
        if read(path)["status"] == "completed"
    }
    for name, record in records.items():
        if "batch1" not in name:
            continue
        baseline = records[name.replace("batch1", "v1")]
        for key in ("audio_s", "pcm_sha256", "warmup_pcm_sha256"):
            if baseline[key] != record[key]:
                raise ValueError(f"프로파일 PCM·워밍업 불일치: {name}")
    print(
        json.dumps(
            {"schema_version": 1, "pairs": pairs, "rp5_profiles": records},
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
