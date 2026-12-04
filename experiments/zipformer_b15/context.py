"""동일 Encoder 출력에서 전체 발화 4경로와 Kiwi 문맥 점수를 대조한다."""

import argparse
import time
from pathlib import Path

import numpy as np
from kiwipiepy import Kiwi

from edge_asr.artifacts import digest, write_json
from edge_asr.dataset import load_audio, load_manifest
from edge_asr.metrics import character_errors, distribution
from experiments.zipformer_b12b.first_token import embeddings, fbank, session
from experiments.zipformer_b14.confidence import Decoder

WEIGHTS = (0, 0.05, 0.1, 0.2, 0.4)


def trial(sample, nets, vocab, kiwi):
    audio = load_audio(sample.audio_path, 16000)
    if audio.sha256 != sample.audio_sha256:
        raise ValueError(f"원음 SHA-256 불일치: {sample.id}")
    frames = embeddings(nets[0], fbank(np.pad(audio.samples, (0, 10240))))
    decoder = Decoder(*nets[1:])

    def transcribe(path):
        return "".join(vocab[token] for token in path[2:]).replace("▁", " ").strip()

    greedy = transcribe(decoder.greedy(frames)[0])
    calls = decoder.joiner_calls
    start = time.perf_counter()
    paths = decoder.beam_scores(frames)
    beam_s = time.perf_counter() - start
    candidates = []
    start = time.perf_counter()
    for path, score in paths.items():
        text = transcribe(path)
        lm = kiwi.analyze(text.replace(" ", ""), top_n=1)[0][1] if text.strip() else 0
        candidates.append({"text": text, "acoustic": score, "kiwi": lm})
    rescore_s = time.perf_counter() - start
    # References enter only after inference and scoring.
    for candidate in candidates:
        candidate["edit"] = character_errors(sample.reference, candidate["text"])
    return {
        "id": sample.id,
        "sha256": audio.sha256,
        "greedy": greedy,
        "greedy_edit": character_errors(sample.reference, greedy),
        "candidates": candidates,
        "greedy_calls": calls,
        "beam_calls": decoder.joiner_calls - calls,
        "beam_s": beam_s,
        "rescore_s": rescore_s,
    }


def summarize(rows, weight):
    def selected(r):
        return max(r["candidates"], key=lambda c: c["acoustic"] + weight * c["kiwi"])

    return {
        "samples": len(rows),
        "characters": sum(r["greedy_edit"]["reference_characters"] for r in rows),
        "greedy_errors": sum(r["greedy_edit"]["errors"] for r in rows),
        "selected_errors": sum(selected(r)["edit"]["errors"] for r in rows),
        "oracle_with_greedy_errors": sum(
            min(r["greedy_edit"]["errors"], *(c["edit"]["errors"] for c in r["candidates"]))
            for r in rows
        ),
        "distinct_text_counts": [len({c["text"] for c in r["candidates"]}) for r in rows],
        "greedy_joiner_calls": sum(r["greedy_calls"] for r in rows),
        "beam_joiner_calls": sum(r["beam_calls"] for r in rows),
        "rescore_ms": distribution([r["rescore_s"] * 1000 for r in rows]),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("manifests", type=Path, nargs="+", help="첫 목록에서만 가중치 선택")
    args = cli.parse_args()
    args.output.mkdir()
    model = Path("models/asr-comparison-20261127-01/zipformer-174m-320ms")
    files = [next(model.glob(f"{part}-*.int8.onnx")) for part in ("encoder", "decoder", "joiner")]
    nets = list(map(session, files))
    tokens = model / "tokens.txt"
    vocab = {
        int(idx): token
        for token, idx in (line.rsplit(maxsplit=1) for line in tokens.read_text().splitlines())
    }
    kiwi = Kiwi(num_workers=1, model_type="cong")
    summary = {
        "scope": "Host ORT isolated files <=18s, full utterance, offline final rerank",
        "models": {p.name: digest(p) for p in [*files, tokens]},
        "suites": {},
    }
    for i, manifest in enumerate(args.manifests):
        samples, sha = load_manifest(manifest, Path.cwd())
        rows = [
            trial(s, nets, vocab, kiwi) for s in samples if s.audio_path.stat().st_size < 18 * 32000
        ]
        write_json(args.output / (manifest.stem + ".json"), rows)
        if i == 0:
            if not rows:
                raise ValueError("개발 목록이 비었습니다.")
            curve = {w: summarize(rows, w)["selected_errors"] for w in WEIGHTS}
            weight = min(WEIGHTS, key=curve.get)
            summary.update(pilot_weight_errors=curve, selected_weight=weight)
        summary["suites"][manifest.stem] = {
            **summarize(rows, weight),
            "beam_only_errors": summarize(rows, 0)["selected_errors"],
            "manifest_sha256": sha,
        }
        write_json(args.output / "summary.json", summary)


if __name__ == "__main__":
    main()
