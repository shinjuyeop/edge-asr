"""B5-2 개발용 환경 잡음·음량 변화 및 warm-state 입력 목록을 만든다."""

import argparse
import math
import subprocess
import sys
import urllib.request
from array import array
from pathlib import Path

from edge_asr.artifacts import digest, read_jsonl, write_json, write_jsonl
from edge_asr.dataset import load_audio, write_wav

E0 = Path("data/evaluation/zipformer-e0-20261130-01")
ESC = (
    "https://raw.githubusercontent.com/karolpiczak/ESC-50/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
)
NOISE = (
    ("keyboard_typing", "1-137-A-32.wav", 137),
    ("rain", "1-17367-A-10.wav", 17367),
    ("engine", "1-18527-A-44.wav", 18527),
    ("washing_machine", "1-21896-A-35.wav", 21896),
)
TARGET = "fleurs-14278025439467391857"
RATE = 16000


def rms(samples):
    return math.sqrt(math.fsum(x * x for x in samples) / len(samples))


def render(directory, sid, samples, reference, **metadata):
    peak = max(map(abs, samples))
    scale = min(1.0, 0.98 / peak) if peak else 1.0
    path = directory / f"{sid}.wav"
    write_wav(path, (round(x * scale * 32768) for x in samples))
    return {
        "id": sid,
        "reference": reference,
        "audio_path": str(path),
        "audio_sha256": digest(path),
        "frames": len(samples),
        "peak_scale": scale,
        **metadata,
    }


def environment(directory, pilot):
    originals, rows, files = directory / "original", [], []
    originals.mkdir()
    for (category, filename, original_id), speech in zip(NOISE, (pilot[i] for i in (0, 2, 8, 11))):
        url = f"{ESC}/audio/{filename}"
        original = originals / filename
        with urllib.request.urlopen(url, timeout=20) as source:
            original.write_bytes(source.read())
        track = array(
            "h",
            subprocess.check_output(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(original),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    str(RATE),
                    "-f",
                    "s16le",
                    "pipe:1",
                ]
            ),
        )
        if sys.byteorder != "little":
            track.byteswap()
        noise = [x / 32768 for x in track]
        noise_rms = rms(noise)
        files.append(
            {
                "category": category,
                "url": url,
                "freesound_id": original_id,
                "sha256": digest(original),
                "license": "CC-BY-NC-3.0",
            }
        )
        silence_level = 10 ** (-42 / 20) / noise_rms
        rows.append(
            render(
                directory,
                f"esc-{category}",
                [x * silence_level for x in noise],
                "",
                noise=filename,
                noise_rms_dbfs=-42,
            )
        )
        audio = load_audio(Path(speech["audio_path"]), RATE)
        if audio.sha256 != speech["audio_sha256"]:
            raise ValueError(f"개발 원음 해시 불일치 {speech['id']}")
        clean = audio.samples
        varied = [
            sample * 10 ** (min(0.0, max(-24.0, 24.0 * (i / RATE - 2))) / 20)
            for i, sample in enumerate(clean)
        ]
        snr_scale = rms(clean) * 10 ** (-10 / 20) / noise_rms
        mixture = [sample + noise[i % len(noise)] * snr_scale for i, sample in enumerate(varied)]
        for variant, pcm in (("gain-sweep", varied), ("gain-sweep-noisy", mixture)):
            rows.append(
                render(
                    directory,
                    f"{speech['id']}-{variant}",
                    pcm,
                    speech["reference"],
                    parent_wav_sha256=audio.sha256,
                    parent_id=speech["id"],
                    level_policy="-24dB first 1s, linear dB ramp to 0dB during second 1s",
                    noise=filename if variant.endswith("noisy") else None,
                    nominal_snr_db=10 if variant.endswith("noisy") else None,
                )
            )
    write_jsonl(directory / "environment.jsonl", rows)
    write_json(directory / "provenance.json", {"source": ESC, "recordings": files})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output
    if output.is_absolute():
        parser.error("Host와 RP5에서 같은 상대 경로를 사용하세요.")
    output.mkdir(parents=True, exist_ok=False)
    pilot = read_jsonl(E0 / "pilot.jsonl")
    onset = read_jsonl(
        Path("results/optimization/zipformer-b5-1-20261201-01/rp5/onset-prefix.jsonl")
    )
    target = next(row for row in onset if row["id"] == TARGET)
    write_jsonl(output / "alt-context.jsonl", [pilot[8], pilot[12], target])
    write_jsonl(output / "long-context.jsonl", [*read_jsonl(E0 / "long1.jsonl"), target])
    write_jsonl(
        output / "paced.jsonl",
        [pilot[0], pilot[11], pilot[14], pilot[2], read_jsonl(E0 / "natural-extra.jsonl")[0]],
    )
    environment(output, pilot)


if __name__ == "__main__":
    main()
