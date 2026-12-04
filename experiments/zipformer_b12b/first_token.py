"""Compare first-token logits with identical Predictor, Joiner and available acoustic frames."""

import argparse
from pathlib import Path

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort

from edge_asr.artifacts import digest, write_json
from edge_asr.dataset import load_audio, load_manifest
from edge_asr.metrics import normalize

RATE = 16000
PREFIX = 3200 * RATE // 1000
STEP_S = 0.04
PENALTIES = (0.0, 0.25, 0.5)


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def fbank(pcm):
    options = knf.FbankOptions()
    options.frame_opts.dither = 0.0
    options.frame_opts.snip_edges = False
    options.mel_opts.num_bins = 80
    options.mel_opts.low_freq = 20.0
    options.mel_opts.high_freq = -400.0
    stream = knf.OnlineFbank(options)
    stream.accept_waveform(RATE, pcm.tolist())
    stream.input_finished()
    return np.stack([stream.get_frame(i) for i in range(stream.num_frames_ready)])


def embeddings(model, features):
    inputs = model.get_inputs()
    metadata = model.get_modelmeta().custom_metadata_map
    window, hop = int(metadata["T"]), int(metadata["decode_chunk_len"])
    states = [
        np.zeros(
            [1 if isinstance(d, str) else d for d in port.shape],
            dtype={"tensor(float)": np.float32, "tensor(int64)": np.int64}[port.type],
        )
        for port in inputs[1:]
    ]
    pieces = []
    for start in range(0, len(features) - window, hop):
        data = [features[None, start : start + window], *states]
        encoded, *states = model.run(None, dict(zip((p.name for p in inputs), data, strict=True)))
        pieces.append(encoded[0])
    return np.concatenate(pieces)


def logits_at_onset(emb, predictor, joiner, tokens, reference, context):
    initial = predictor.run(None, {"y": np.asarray([context], np.int64)})[0]
    # Dynamic quantization would share an activation range across a batch, so
    # keep each joiner input at batch size one as in the greedy runtime.
    scores = np.concatenate(
        [
            joiner.run(None, {"encoder_out": frame[None, :], "decoder_out": initial})[0]
            for frame in emb
        ]
    )
    best = np.argmax(scores[:, 1:], axis=1) + 1
    margin = scores[np.arange(len(scores)), best] - scores[:, 0]
    ids = {i: token for token, i in tokens.items()}
    first_by_penalty = {}
    for penalty in PENALTIES:
        frames = np.flatnonzero((margin + penalty > 0) & (best != tokens["<unk>"]))
        if not len(frames):
            first_by_penalty[str(penalty)] = None
        else:
            first = frames[0]
            first_by_penalty[str(penalty)] = {
                "s": float(first * STEP_S),
                "token": ids[best[first]],
                "nonblank_minus_blank": float(margin[first]),
            }
    return {
        "reference_token": reference,
        "predictor_context_ids": context,
        "first_nonblank": first_by_penalty,
        "best_nonblank": [ids[index] for index in best],
        "best_nonblank_minus_blank": margin.tolist(),
        "reference_minus_blank": (scores[:, tokens[reference]] - scores[:, 0]).tolist(),
        "reference_rank": (1 + (scores > scores[:, [tokens[reference]]]).sum(axis=1)).tolist(),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("predecessor")
    cli.add_argument("decoder_dir", type=Path, help="Pinned deployment Predictor/Joiner directory")
    cli.add_argument("encoder320", type=Path)
    cli.add_argument("encoder160", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("samples", nargs="+")
    args = cli.parse_args()
    manifest, manifest_sha = load_manifest(args.manifest, Path.cwd())
    by_id = {s.id: s for s in manifest}

    paths = {"320": args.encoder320, "160": args.encoder160}
    for name in ("decoder", "joiner"):
        (paths[name],) = args.decoder_dir.glob(f"{name}*.int8.onnx")
    paths["tokens"] = args.decoder_dir / "tokens.txt"
    nets = {key: session(path) for key, path in paths.items() if key != "tokens"}
    tokens = {
        token: int(index)
        for token, index in (
            line.rsplit(maxsplit=1) for line in paths["tokens"].read_text().splitlines()
        )
    }

    def sound(sample):
        audio = load_audio(sample.audio_path, RATE)
        if sample.audio_sha256 and audio.sha256 != sample.audio_sha256:
            raise ValueError(f"PCM asset mismatch: {sample.id}")
        return np.asarray(audio.samples, dtype=np.float32), audio.sha256

    predecessor, previous_sha = sound(by_id[args.predecessor])
    prefix_speech = np.zeros(PREFIX, dtype=np.float32)
    prefix_speech[: 2 * RATE] = predecessor[: 2 * RATE]
    prefixes = {
        "zero_cache": np.empty(0, dtype=np.float32),
        "silence_cache": np.zeros(PREFIX, dtype=np.float32),
        "speech_then_1.2s_silence_cache": prefix_speech,
    }
    rows = []
    for key in args.samples:
        sample = by_id[key]
        pcm, audio_sha = sound(sample)
        reference = normalize(sample.reference)[0]
        if reference not in tokens:
            raise ValueError(f"Reference onset token not in vocabulary: {key}")
        for mode, prefix in prefixes.items():
            features = fbank(np.concatenate((prefix, pcm[: 3 * RATE], np.zeros(RATE))))
            onset_frame = round(len(prefix) / RATE / STEP_S)
            enc = {
                ms: embeddings(nets[ms], features)[onset_frame : onset_frame + 60]
                for ms in ("320", "160")
            }
            if enc["320"].shape != enc["160"].shape:
                raise ValueError(f"Chunks not aligned: {key}")
            blank = tokens["<blk>"]
            probes = {
                scope: {
                    ms: logits_at_onset(
                        hidden, nets["decoder"], nets["joiner"], tokens, reference, context
                    )
                    for ms, hidden in enc.items()
                }
                for scope, context in (
                    ("empty", (-1, blank)),
                    ("after_space", (blank, tokens["▁"])),
                )
            }
            delta = enc["320"] - enc["160"]
            rows.append(
                {
                    "id": key,
                    "audio_sha256": audio_sha,
                    "mode": mode,
                    "encoder_embedding_rms_difference": float(np.sqrt(np.mean(delta**2))),
                    "encoder_embedding_max_difference": float(np.max(np.abs(delta))),
                    "probes": probes,
                }
            )
    write_json(
        args.output,
        {
            "scope": "Host ORT; fixed predictor contexts; prefix is encoder-only pre-roll",
            "frame_s": STEP_S,
            "ort_version": ort.__version__,
            "kaldi_native_fbank_version": knf.__version__,
            "manifest_sha256": manifest_sha,
            "preceding_id": args.predecessor,
            "preceding_audio_sha256": previous_sha,
            "files_sha256": {name: digest(path) for name, path in paths.items()},
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
