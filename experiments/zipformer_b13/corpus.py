"""Prepare speaker-disjoint Seoul research audio with annotated continuous context."""

import argparse
import hashlib
import re
import subprocess
import wave
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from edge_asr.artifacts import digest, read_jsonl, write_json, write_jsonl
from edge_asr.metrics import normalize
from edge_asr.textgrid import label_kind, read_textgrid
from edge_asr.tools.data import longform

RATE = 16000
SEED = "zipformer-b13-seoul-v1"
MEMBER = re.compile(r"(s\d{2})[mf]\d{2}[mf]\d\.TextGrid")


def priority(value):
    return hashlib.sha256(f"{SEED}/{value}".encode()).hexdigest()


def exclusions(root):
    speakers, references, pcm = {"s01", "s03"}, set(), set()
    for path in sorted((root / "data/evaluation").rglob("*.jsonl")):
        for row in read_jsonl(path):
            if isinstance(row.get("reference"), str):
                references.add(normalize(row["reference"]))
            if row.get("pcm16_sha256"):
                pcm.add(row["pcm16_sha256"])
            for field in ("speaker_id", "id", "audio_path", "label_member"):
                if speaker := re.search(r"(?:^|[/_-])(s\d{2})(?:[mf]\d{2}|$)", str(row.get(field))):
                    speakers.add(speaker[1])
    return speakers, references, pcm


def windows(intervals, minimum, maximum):
    """Take disjoint regions of complete utterances and keep real gaps in each."""
    start = None
    texts = []
    end = 0.0
    for slot, row in enumerate(intervals):
        kind = label_kind(row.text)
        if kind == "excluded" or (start is not None and row.end - start > maximum):
            if texts and end - start >= minimum:
                yield start, end, " ".join(texts)
            start, texts = None, []
        if kind != "speech":
            continue
        if start is None:
            start = row.start
            if slot and intervals[slot - 1].text == "<SIL>":
                start = max(intervals[slot - 1].start, start - 0.25)
        end = row.end
        texts.append(row.text.strip())
        if end - start >= minimum:
            yield start, end, " ".join(texts)
            start, texts = None, []
    if texts and end - start >= minimum:
        yield start, end, " ".join(texts)


def audio(packed):
    return subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-i",
            "pipe:0",
            "-ac",
            "1",
            "-ar",
            str(RATE),
            "-f",
            "s16le",
            "pipe:1",
        ],
        input=packed,
        capture_output=True,
        check=True,
        timeout=60,
    ).stdout


def save_wave(path, pcm):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        stream.writeframes(pcm)


def prepare(destination, per_train):
    root = Path.cwd()
    excluded, references, pcm_hashes = exclusions(root)
    source = root / longform.SEOUL
    for name, sha in longform.ARCHIVES.items():
        if digest(source / name) != sha:
            raise ValueError(f"잘못된 서울말뭉치 원본: {name}")
    rows = {}
    rejected = Counter()
    destination.mkdir(parents=True)
    with (
        ZipFile(source / "label-TextGrid.zip") as labels,
        ZipFile(source / "sound-flac.zip") as sounds,
    ):
        members = sorted(n for n in labels.namelist() if MEMBER.fullmatch(n))
        speakers = sorted({m[:3] for m in members} - excluded, key=priority)
        if len(speakers) < 10:
            raise ValueError(f"화자 분리에 필요한 새 화자 부족: {speakers}")
        groups = (
            ("independent", speakers[:5], 3, 12, 18),
            ("validation", speakers[5:8], 16, 3, 8),
            ("training", speakers[8:], per_train, 3, 12),
        )
        for split, selected, quota, minimum, maximum in groups:
            output = destination / split
            output.mkdir()
            rows[split] = []
            for speaker in selected:
                total = 0
                for member in sorted((m for m in members if m[:3] == speaker), key=priority):
                    label = labels.read(member)
                    tiers = read_textgrid(label).tiers
                    utterances = next(t for t in tiers if t.name == "utt.ortho.")
                    options = list(windows(utterances.intervals, minimum, maximum))
                    options.sort(key=lambda r: priority(f"{member}/{r[0]:.5f}"))
                    if not options:
                        continue
                    packed = sounds.read(Path(member).stem + ".flac")
                    samples = audio(packed)
                    original_sha = hashlib.sha256(packed).hexdigest()
                    label_sha = hashlib.sha256(label).hexdigest()
                    for start, end, text in options:
                        normalized = normalize(text)
                        if not normalized or normalized in references:
                            rejected["normalized_reference"] += 1
                            continue
                        lo, hi = round(start * RATE), round(end * RATE)
                        if not 0 <= lo < hi <= len(samples) // 2:
                            rejected["out_of_source"] += 1
                            continue
                        pcm = samples[2 * lo : 2 * hi]
                        pcm_sha = hashlib.sha256(pcm).hexdigest()
                        if pcm_sha in pcm_hashes:
                            rejected["pcm16"] += 1
                            continue
                        sid = f"seoul-{Path(member).stem}-{lo}-{hi}"
                        wav = output / f"{sid}.wav"
                        save_wave(wav, pcm)
                        rows[split].append(
                            {
                                "id": sid,
                                "audio_path": str(wav),
                                "speaker_id": speaker,
                                "original_sha256": original_sha,
                                "label_sha256": label_sha,
                                "label_member": member,
                                "source_pcm16_frames": [lo, hi],
                                "audio_sha256": digest(wav),
                                "pcm16_sha256": pcm_sha,
                                "reference": text,
                                "frames": hi - lo,
                                "split": split,
                                "license": "CC-BY-NC-2.0",
                            }
                        )
                        references.add(normalized)
                        pcm_hashes.add(pcm_sha)
                        total += 1
                        if total == quota:
                            break
                    if total == quota:
                        break
                if not total:
                    raise ValueError(f"정렬된 발화를 얻지 못한 화자: {speaker}")
            write_jsonl(destination / f"{split}.jsonl", rows[split])
    write_json(
        destination / "corpus.json",
        {
            "seed": SEED,
            "archives": longform.ARCHIVES,
            "excluded_speakers": sorted(excluded),
            "rejections": dict(rejected),
            "splits": {
                split: {
                    "manifest_sha256": digest(destination / f"{split}.jsonl"),
                    "speakers": sorted({r["speaker_id"] for r in selected}),
                    "count": len(selected),
                    "seconds": sum(r["frames"] for r in selected) / RATE,
                }
                for split, selected in rows.items()
            },
        },
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--per-train-speaker", type=int, default=64)
    args = cli.parse_args()
    if args.per_train_speaker < 1:
        cli.error("--per-train-speaker must be positive")
    prepare(args.destination, args.per_train_speaker)


if __name__ == "__main__":
    main()
