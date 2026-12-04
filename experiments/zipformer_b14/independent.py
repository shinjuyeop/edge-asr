"""Freeze the unused B13 Seoul split and unseen FLEURS test recordings."""

import argparse
import hashlib
import tempfile
import wave
from pathlib import Path
from tarfile import open as open_tar

from edge_asr.artifacts import digest, iter_jsonl, write_json, write_jsonl
from edge_asr.metrics import normalize
from edge_asr.tools.data.external import checked_member, convert
from edge_asr.tools.data.fixed100 import FLEURS_REVISION, SOURCES, fleurs_candidates

CACHE = Path("data/sources/edge100-20261109-01")
SEOUL = Path("data/training/zipformer-b13-20261204-01/independent.jsonl")
SEOUL_SHA = "dc83b1645cff4836085feb16d86e94a0101ed60b815929f19d5384870a6a02d5"
SEED = "edge-asr-b14-holdout-v1"


def exclusion_set():
    manifests = [
        *Path("data/evaluation").rglob("*.jsonl"),
        *Path("data/training/zipformer-b13-20261204-01").glob("*.jsonl"),
        *Path("results/optimization").glob("*/inputs/*.jsonl"),
    ]
    excluded = {
        key: set() for key in ("id", "audio_sha256", "pcm16_sha256", "sentence_id", "reference")
    }
    for manifest in sorted(manifests):
        for row in iter_jsonl(manifest):
            for key in excluded:
                if row.get(key) is not None:
                    item = row[key]
                    if key == "reference":
                        item = normalize(item)
                    elif key == "sentence_id":
                        item = str(item)
                    excluded[key].add(item)
    return excluded, len(manifests)


def prepare(out, *, fleurs_only=False):
    if not out.is_relative_to(Path("data/evaluation")) or out.exists():
        raise ValueError("Expected a new path under data/evaluation")
    for filename in ("fleurs-test.tar.gz", "fleurs-test.tsv"):
        if digest(CACHE / filename) != SOURCES[filename][1]:
            raise ValueError(f"FLEURS hash mismatch: {filename}")
    if not fleurs_only and digest(SEOUL) != SEOUL_SHA:
        raise ValueError("B13 Seoul manifest changed")
    seed = "edge-asr-b15-fleurs-v1" if fleurs_only else SEED
    quota = 20 if fleurs_only else 10
    excluded, checked = exclusion_set()
    candidates = {}
    for row in fleurs_candidates(CACHE, set()):
        if (
            row["id"] not in excluded["id"]
            and str(row["sentence_id"]) not in excluded["sentence_id"]
            and normalize(row["reference"]) not in excluded["reference"]
        ):
            candidates[row["member"]] = row
    blobs = {}
    with open_tar(CACHE / "fleurs-test.tar.gz", "r:gz") as archive:
        for member in archive:
            name = checked_member(member).name
            if member.isfile() and name in candidates:
                blobs[name] = archive.extractfile(member).read()
    with tempfile.TemporaryDirectory(prefix=".b14-", dir=out.parent) as tmp:
        stage = Path(tmp) / "data"
        (stage / "wav").mkdir(parents=True)
        selected = []
        for gender in ("male", "female"):
            n = 0
            sample_pool = sorted(
                (r for r in candidates.values() if r["gender"] == gender),
                key=lambda row: hashlib.sha256(f"{seed}/{row['id']}".encode()).digest(),
            )
            for row in sample_pool:
                wav = blobs[row["member"]]
                path = Path("wav") / (row["id"] + ".wav")
                source = Path(tmp) / "source.wav"
                source.write_bytes(wav)
                convert(source, stage / path, row["frames"])
                wav_sha = digest(stage / path)
                with wave.open(str(stage / path), "rb") as pcm:
                    pcm_sha = hashlib.sha256(pcm.readframes(pcm.getnframes())).hexdigest()
                ref = normalize(row["reference"])
                if (
                    wav_sha in excluded["audio_sha256"]
                    or pcm_sha in excluded["pcm16_sha256"]
                    or ref in excluded["reference"]
                    or str(row["sentence_id"]) in excluded["sentence_id"]
                ):
                    (stage / path).unlink()
                    continue
                selected.append(
                    {
                        **row,
                        "audio_path": (out / path).as_posix(),
                        "audio_sha256": wav_sha,
                        "source_audio_sha256": hashlib.sha256(wav).hexdigest(),
                        "pcm16_sha256": pcm_sha,
                        "license": "CC-BY-4.0",
                        "dataset_revision": FLEURS_REVISION,
                        "split": "independent_b15" if fleurs_only else "independent_b14",
                        "condition": "independent_read",
                    }
                )
                excluded["reference"].add(ref)
                excluded["audio_sha256"].add(wav_sha)
                excluded["pcm16_sha256"].add(pcm_sha)
                excluded["sentence_id"].add(str(row["sentence_id"]))
                n += 1
                if n == quota:
                    break
            if n != quota:
                raise ValueError(f"Too few unused FLEURS clips: {gender} {n}")
        seoul = [] if fleurs_only else list(iter_jsonl(SEOUL))
        manifest = stage / "manifest.jsonl"
        write_jsonl(manifest, [*seoul, *selected])
        write_json(
            stage / "freeze.json",
            {
                "seed": seed,
                "manifest_sha256": digest(manifest),
                **({} if fleurs_only else {"seoul_sha256": SEOUL_SHA}),
                "fleurs_revision": FLEURS_REVISION,
                "seoul_count": len(seoul),
                "fleurs_count": len(selected),
                "historical_manifests_checked": checked,
                "fleurs_identity_scope": "unique recording, TSV sentence, normalized transcript and PCM; speaker IDs absent",
            },
        )
        stage.rename(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--b15-fleurs-only", action="store_true")
    args = cli.parse_args()
    prepare(args.output, fleurs_only=args.b15_fleurs_only)
