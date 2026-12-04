"""Inspect token margins and a bounded N-best oracle on the same Encoder outputs."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from edge_asr.artifacts import digest, write_json
from edge_asr.dataset import load_audio, load_manifest
from edge_asr.metrics import character_errors, distribution, normalize
from edge_asr.viewer.boundary_errors import aligned_edits
from experiments.zipformer_b12b.first_token import embeddings, fbank, session

HORIZON = 64
HELD = 4
PENALTY = 0.25
STEP_S = 0.04


class Decoder:
    def __init__(self, predictor, joiner):
        self.predictor = predictor
        self.joiner = joiner
        self.projections = {}
        self.joiner_calls = 0

    def scores(self, frame, tokens):
        key = tokens[-2:]
        if key not in self.projections:
            self.projections[key] = self.predictor.run(None, {"y": np.array([key], np.int64)})[0]
        values = (
            self.joiner.run(
                None, {"encoder_out": frame[None, :], "decoder_out": self.projections[key]}
            )[0]
            .reshape(-1)
            .astype(np.float64)
        )
        self.joiner_calls += 1
        values[0] -= PENALTY
        return values

    def greedy(self, frames, tokens=(-1, 0), *, probe=False):
        emitted = []
        for index, frame in enumerate(frames):
            values = self.scores(frame, tokens)
            best = int(values.argmax())
            if best in (0, 2):
                continue
            tokens += (best,)
            if probe:
                # Match the native result's temperature, while keeping logits unscaled.
                scaled = (values - values[best]) / 2
                weights = np.exp(scaled)
                weights /= weights.sum()
                best_two = np.partition(values, -2)[-2:]
                emitted.append(
                    {
                        "token": best,
                        "s": index * STEP_S,
                        "margin": float(best_two.max() - best_two.min()),
                        "blank_margin": float(values[best] - values[0]),
                        "posterior_temperature2": float(weights[best]),
                        "entropy_temperature2": float(-np.sum(weights * np.log(weights))),
                    }
                )
        return tokens, emitted

    def beam_scores(self, frames):
        beams = {(-1, 0): 0.0}
        for frame in frames:
            expanded = {}
            for tokens, prior in beams.items():
                values = self.scores(frame, tokens)
                values -= np.logaddexp.reduce(values)
                # Keep the blank transition and the strongest distinct lexical extensions.
                values[0] = np.logaddexp(values[0], values[2])
                values[2] = -np.inf
                top = np.argpartition(values[1:], -HELD)[-HELD:] + 1
                for target in (0, *top):
                    result = tokens if target == 0 else tokens + (int(target),)
                    score = float(values[target]) + prior
                    expanded[result] = float(np.logaddexp(expanded.get(result, -np.inf), score))
            beams = dict(sorted(expanded.items(), key=lambda item: (-item[1], item[0]))[:HELD])
        return beams

    def beam(self, frames):
        return list(self.beam_scores(frames))


def trial(encoder, predictor, joiner, token_table, sample):
    sound = load_audio(sample.audio_path, 16000)
    features = fbank(np.pad(sound.samples, (0, 10240)))
    encoded = embeddings(encoder, features)
    decoder = Decoder(predictor, joiner)
    baseline, emissions = decoder.greedy(encoded, probe=True)
    calls = decoder.joiner_calls

    def text(tokens):
        return "".join(token_table[i] for i in tokens[2:]).replace("▁", " ")

    baseline_text = text(baseline)
    scored = character_errors(sample.reference, baseline_text)
    ref, hyp = normalize(sample.reference), normalize(baseline_text)
    _, edits = aligned_edits(ref, hyp)
    mistakes = {j for op, _, j in edits if op != "D"}
    j = 0
    tokens = []
    for item in emissions:
        lexical = normalize(token_table[item["token"]].replace("▁", " "))
        if len(lexical) == 1:
            tokens.append({**item, "error": j in mistakes})
        j += len(lexical)
    half = min(len(encoded), HORIZON)
    candidates = decoder.beam(encoded[:half])
    results = [decoder.greedy(encoded[half:], path)[0] for path in candidates]
    ranked = [character_errors(sample.reference, text(result))["errors"] for result in results]
    return {
        "id": sample.id,
        "frames": len(encoded),
        "baseline_errors": scored["errors"],
        "reference_characters": len(ref),
        "top_beam_then_greedy_errors": ranked[0],
        "oracle_including_baseline_errors": min(scored["errors"], *ranked),
        "alternative_errors": ranked,
        "greedy_joiner_calls": calls,
        "extra_joiner_calls": decoder.joiner_calls - calls,
        "token_observations": tokens,
        "uncertain_first_1_2s": any(row["margin"] <= 0.75 and row["s"] <= 1.2 for row in tokens),
        "deletions": scored["deletions"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    directory = Path("models/asr-comparison-20261127-01/zipformer-174m-320ms")
    models = [
        next(directory.glob(f"{name}-*.int8.onnx")) for name in ("encoder", "decoder", "joiner")
    ]
    table = {
        int(index): token
        for token, index in (
            line.rsplit(maxsplit=1) for line in (directory / "tokens.txt").read_text().splitlines()
        )
    }
    samples, manifest_hash = load_manifest(args.manifest, Path.cwd())
    results = [
        trial(*nets, table, sample)
        for nets in [tuple(map(session, models))]
        for sample in samples
        if 0 < sample.audio_path.stat().st_size < 16000 * 2 * 18
    ]
    accuracy = Counter(row["error"] for result in results for row in result["token_observations"])
    margins = {
        str(error): {
            k: distribution(
                [
                    row[k]
                    for result in results
                    for row in result["token_observations"]
                    if row["error"] == error
                ]
            )
            for k in ("margin", "blank_margin", "posterior_temperature2", "entropy_temperature2")
        }
        for error in (False, True)
    }
    write_json(
        args.output,
        {
            "scope": "Host ORT, fresh isolated streams, bounded same-Encoder prefix, oracle uses references",
            "manifest_sha256": manifest_hash,
            "models": {p.name: digest(p) for p in models},
            "vocabulary_sha256": digest(directory / "tokens.txt"),
            "beam_paths": HELD,
            "beam_horizon_frames": HORIZON,
            "margin_gate": 0.75,
            "counts": accuracy,
            "margin_distributions": margins,
            "samples": results,
        },
    )


if __name__ == "__main__":
    main()
