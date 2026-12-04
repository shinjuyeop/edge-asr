"""Reserve a fresh Seoul audio split after candidate selection, without using ASR outputs."""

import argparse
import re
import tempfile
from pathlib import Path

from edge_asr.artifacts import digest, read_jsonl, write_json, write_jsonl
from edge_asr.metrics import normalize
from edge_asr.tools.data import e0, longform


def prepare(destination, calibration):
    if not destination.is_relative_to(e0.EVAL) or destination == e0.EVAL or destination.exists():
        raise ValueError("Use a new path under data/evaluation")
    root = Path.cwd()
    manifests = sorted((root / e0.EVAL).rglob("*.jsonl")) + sorted((root / e0.B1).glob("*.jsonl"))
    speakers = {"s01", "s03"}
    refs, wavs, pcms = set(), set(), set()
    for manifest in manifests:
        for row in read_jsonl(manifest):
            if isinstance(row.get("reference"), str):
                refs.add(normalize(row["reference"]))
            if row.get("audio_sha256"):
                wavs.add(row["audio_sha256"])
            if row.get("pcm16_sha256"):
                pcms.add(row["pcm16_sha256"])
            for key in ("speaker_id", "label_member", "id"):
                match = re.search(r"(?:^|[-_/])(s\d{2})(?:[mf]\d{2}|$)", str(row.get(key, "")))
                if match:
                    speakers.add(match[1])
    before = sorted(speakers)
    with tempfile.TemporaryDirectory(prefix=".b12c-", dir=destination.parent) as tmp:
        stage = Path(tmp) / "assets"
        (stage / "wav").mkdir(parents=True)
        (stage / "original").mkdir()
        rows = longform.prepare_natural(
            root,
            stage,
            destination,
            selection=lambda archive: e0.natural_selection(archive, speakers, refs, count=6),
            keep_original=False,
        )
        for row in rows:
            if row["audio_sha256"] in wavs or row["pcm16_sha256"] in pcms:
                raise ValueError(f"Evaluation audio already present: {row['id']}")
            row.update(split="b12c_independent", condition="natural_fresh")
        write_jsonl(stage / "manifest.jsonl", rows)
        write_json(
            stage / "suite.json",
            {
                "selection": "six previously unused Seoul speakers with aligned source labels",
                "excluded_speakers": before,
                "calibration_sha256": digest(calibration),
                "manifest_sha256": digest(stage / "manifest.jsonl"),
                "speaker_ids": sorted(row["speaker_id"] for row in rows),
            },
        )
        stage.rename(destination)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    cli.add_argument("calibration", type=Path)
    args = cli.parse_args()
    prepare(args.destination, args.calibration)


if __name__ == "__main__":
    main()
