"""고정 개발 원음의 잡음 혼합 및 60Hz 인과적 고역 통과 대조."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from edge_asr.artifacts import digest, read_jsonl, write_jsonl
from edge_asr.dataset import load_audio, write_wav

E0 = Path("data/evaluation/zipformer-e0-20261130-01")
NOISE = Path("data/sources/rirs-noises-20261029-01")


def pcm(row):
    audio = load_audio(Path(row["audio_path"]), 16000)
    if audio.sha256 != row["audio_sha256"]:
        raise ValueError(row["id"])
    return np.asarray(audio.samples, dtype=np.float64)


def save(directory, name, row, values):
    path = directory / f"{name}.wav"
    integers = np.clip(np.rint(values * 32768), -32768, 32767).astype("<i2")
    write_wav(path, integers.tobytes())
    return {**row, "audio_path": str(path), "audio_sha256": digest(path)}


def high_pass(samples):
    alpha = math.exp(-2 * math.pi * 60 / 16000)
    output = np.empty_like(samples)
    last_x = last_y = 0.0
    for index, x in enumerate(samples):
        last_y = alpha * (last_y + x - last_x)
        output[index] = last_y
        last_x = x
    return output


def main(out):
    out.mkdir()
    noise_rows = [
        r
        for r in json.loads((NOISE / "acquisition.json").read_text())["files"]
        if r["path"].endswith(".wav")
    ]
    pilot = read_jsonl(E0 / "pilot.jsonl")
    mixed = []
    for i, item in enumerate(noise_rows):
        speech = pilot[i]
        x = pcm(speech)
        noise = pcm(
            {"id": item["path"], "audio_path": NOISE / item["path"], "audio_sha256": item["sha256"]}
        )
        n = np.resize(noise, len(x))
        ratio = math.sqrt(float(np.mean(x * x) / np.mean(n * n))) * 10 ** (-10 / 20)
        y = x + n * ratio
        row = {
            **speech,
            "id": f"mix-{i}",
            "parent_wav_sha256": speech["audio_sha256"],
            "noise_sha256": item["sha256"],
            "snr_db": 10,
        }
        mixed.append(save(out, row["id"], row, y / max(1, np.abs(y).max() / 0.98)))
    suites = {k: read_jsonl(E0 / f"{k}.jsonl") for k in ("pilot", "low-volume", "silence")}
    suites["onset"] = read_jsonl(
        Path("results/optimization/zipformer-b13-20261204-01/host/onset-audit-from-rp5.jsonl")
    )
    suites["mixture"] = mixed
    for suite, rows in suites.items():
        write_jsonl(out / f"{suite}-original.jsonl", rows)
        filtered = [
            save(out, f"{suite}-{i}", row, high_pass(pcm(row))) for i, row in enumerate(rows)
        ]
        write_jsonl(out / f"{suite}-hp60.jsonl", filtered)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    main(p.parse_args().output)
