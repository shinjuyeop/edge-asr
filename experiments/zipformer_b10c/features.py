"""Generate real fbank windows for the RP5 diagnostic Encoder."""

import argparse
import tomllib
from pathlib import Path

import numpy as np

from edge_asr.adapters.zipformer import ZipformerAdapter
from edge_asr.artifacts import digest, read_jsonl, write_json
from edge_asr.dataset import load_audio

DATA = Path("data/evaluation/zipformer-e0-20261130-01")
CONFIG = Path("configs/zipformer/cpu-efficient-blank025.toml")
SAMPLES = (
    ("normal", "smoke", 1),
    ("low-volume", "smoke", 2),
    ("natural", "pilot", 15),
    ("silence-resume", "endpoint", 5),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--long5", action="store_true", help="only the full E0 long5 input")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = tomllib.loads(CONFIG.read_text())["model"]
    adapter = ZipformerAdapter(cfg, 16000, Path.cwd())
    adapter.load()
    selected = []
    samples = (("long5", "long5", 0),) if args.long5 else SAMPLES
    for label, dataset, index in samples:
        row = read_jsonl(DATA / f"{dataset}.jsonl")[index]
        path = Path(row["audio_path"])
        if digest(path) != row["audio_sha256"]:
            raise ValueError(f"PCM source hash mismatch: {path}")
        audio = load_audio(path, 16000)
        pcm = np.frombuffer(audio.samples, dtype=np.float32)
        if label != "long5":
            pcm = pcm[: 16000 * 22]
        stream = adapter.start_stream()
        for start in range(0, len(pcm), 1600):
            adapter.feed(stream, pcm[start : start + 1600])
        steps = (len(pcm) // 160 - 46) // 32 + 1
        with (args.output / f"{label}.f32").open("xb") as data:
            for step in range(steps):
                frames = np.asarray(stream.get_frames(step * 32, 45), dtype="<f4").reshape(45, 80)
                data.write(frames.tobytes())
        selected.append(
            {
                "label": label,
                "id": row["id"],
                "source_sha256": row["audio_sha256"],
                "audio_seconds_used": len(pcm) / 16000,
                "encoder_chunks": steps,
                "known_silence_start_s": 0 if label == "silence-resume" else None,
                "known_silence_end_s": 12 if label == "silence-resume" else None,
            }
        )
    write_json(args.output / "features.json", {"config_sha256": digest(CONFIG), "inputs": selected})


if __name__ == "__main__":
    main()
