"""Collect FFN ranges with native 320ms feature windows and evolving Encoder state."""

import argparse
import hashlib
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import onnx
import onnxruntime as ort

from edge_asr.artifacts import digest, read_jsonl, write_json
from edge_asr.dataset import load_audio
from experiments.zipformer_b12b.first_token import fbank
from experiments.zipformer_b12c.graphs import selected

RATE = 16000
EVALUATION = Path("data/evaluation")


def pcm(path):
    return np.frombuffer(load_audio(path, RATE).samples, dtype=np.float32)


def metadata_only(path):
    # Overlap check uses identifiers and hashes from the frozen lists.
    return [
        {
            "id": r.get("id"),
            "sha": r.get("audio_sha256"),
            "speaker": r.get("speaker_id") if r.get("source") == "seoul_corpus" else None,
        }
        for r in read_jsonl(path)
    ]


def sources():
    e0 = EVALUATION / "zipformer-e0-20261130-01"
    reserved = [r for p in sorted(e0.glob("*.jsonl")) for r in metadata_only(p)]
    used_ids = {r["id"] for r in reserved} | set(
        read_jsonl(EVALUATION / "m23-stress/long-120.jsonl")[0]["source_ids"]
    )
    used_hashes = {r["sha"] for r in reserved}
    used_speakers = {r["speaker"] for r in reserved}
    reading = []
    files = []
    for row in read_jsonl(EVALUATION / "kss-dev50/manifest.jsonl"):
        if row["id"] in used_ids or row["audio_sha256"] in used_hashes:
            continue
        path = Path(row["audio_path"])
        sha = digest(path)
        if sha != row["audio_sha256"]:
            raise ValueError(f"Source hash changed: {path}")
        reading.append(pcm(path))
        files.append({"id": row["id"], "path": str(path), "sha256": sha})
        if len(reading) == 8:
            break
    if len(reading) != 8:
        raise ValueError("Need eight PCM sources disjoint from the E0 and sustained inputs")
    archive = Path("data/sources/seoul-corpus-20261029-01/sound-flac.zip")
    natural = []
    with ZipFile(archive) as file:
        for member in ("s01m16f1.flac", "s03m18f1.flac"):
            if member[:3] in used_speakers or member not in file.namelist():
                continue
            data = file.read(member)
            waveform = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    "pipe:0",
                    "-ss",
                    "90",
                    "-t",
                    "24",
                    "-ac",
                    "1",
                    "-ar",
                    str(RATE),
                    "-f",
                    "f32le",
                    "pipe:1",
                ],
                input=data,
                capture_output=True,
                check=True,
            ).stdout
            if len(waveform) != 24 * RATE * 4:
                raise ValueError(f"Incomplete natural PCM: {member}")
            natural.append(np.frombuffer(waveform, dtype=np.float32))
            files.append(
                {
                    "id": member,
                    "path": str(archive),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "speaker": member[:3],
                    "offset_s": 90,
                    "duration_s": 24,
                }
            )
    if not natural:
        raise ValueError("No Seoul speaker disjoint from the evaluation")
    gap = np.zeros(RATE * 2, np.float32)
    quiet = np.concatenate(reading[4:]) * np.float32(10 ** (-24 / 20))
    noise_path = Path(
        "data/sources/rirs-noises-20261029-01/RIRS_NOISES/pointsource_noises/noise-free-sound-0005.wav"
    )
    noise = pcm(noise_path)[: RATE * 8]
    noise = noise * np.float32(10 ** (-35 / 20) / np.sqrt(np.mean(np.square(noise))))
    files.append(
        {
            "id": "noise",
            "path": str(noise_path),
            "sha256": digest(noise_path),
            "target_rms_dbfs": -35,
        }
    )
    streams = {
        "ordinary": np.concatenate([*reading[:2], gap, *reading[2:4]]),
        "natural": np.concatenate(natural),
        "reading": np.concatenate(reading),
        "quiet": quiet,
        "noise-resume": np.concatenate([reading[0], gap, noise, gap, quiet, gap, reading[-1]]),
    }
    return files, streams


def calibrate(path, scope):
    graph = onnx.load(path)
    producer = {port: node for node in graph.graph.node for port in node.output}
    node_names = set()
    for node in graph.graph.node:
        base = node.name.removesuffix("_quant")
        if node.op_type == "MatMulInteger" and selected(base, scope):
            node_names.add(producer[node.input[0]].input[0])
            node_names.add(base + "_output_0")
    taps = sorted(node_names)
    normal_outputs = [port.name for port in graph.graph.output]
    graph.graph.output.extend(
        onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None) for name in taps
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(
        graph.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    inputs = session.get_inputs()
    chunk, hop = (
        int(session.get_modelmeta().custom_metadata_map[key]) for key in ("T", "decode_chunk_len")
    )
    files, streams = sources()
    ranges = np.column_stack([np.full(len(taps), np.inf), np.full(len(taps), -np.inf)])
    receipts = []
    for name, waveform in streams.items():
        features = fbank(waveform)
        states = [
            np.zeros(
                [1 if isinstance(dim, str) else dim for dim in p.shape],
                dtype={"tensor(float)": np.float32, "tensor(int64)": np.int64}[p.type],
            )
            for p in inputs[1:]
        ]
        total = 0
        for start in range(0, len(features) - chunk + 1, hop):
            feed = dict(
                zip(
                    (p.name for p in inputs),
                    [features[None, start : start + chunk], *states],
                    strict=True,
                )
            )
            outputs = session.run(normal_outputs + taps, feed)
            states = outputs[1 : len(normal_outputs)]
            values = outputs[len(normal_outputs) :]
            ranges[:, 0] = np.minimum(ranges[:, 0], [v.min() for v in values])
            ranges[:, 1] = np.maximum(ranges[:, 1], [v.max() for v in values])
            total += 1
        receipts.append(
            {
                "name": name,
                "duration_s": len(waveform) / RATE,
                "chunks": total,
                "warm_cache_chunks": max(0, total - 1),
                "float32_pcm_sha256": hashlib.sha256(waveform.tobytes()).hexdigest(),
            }
        )
    if not np.isfinite(ranges).all():
        raise ValueError("Nonfinite range")
    return {
        "encoder_sha256": digest(path),
        "scope": scope,
        "onnxruntime": ort.__version__,
        "method": "MinMax U8 from processed 320ms stream",
        "sources": files,
        "streams": receipts,
        "ranges": dict(zip(taps, ranges.tolist(), strict=True)),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("encoder", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--scope", default="all")
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    write_json(args.output, calibrate(args.encoder, args.scope))


if __name__ == "__main__":
    main()
