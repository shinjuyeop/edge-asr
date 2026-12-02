"""Replace only the measured M=2 projections in the saved RP5 V1 optimized graph."""

import argparse
import json
from pathlib import Path

import onnx

from edge_asr.artifacts import digest, write_json
from experiments.zipformer_b10c.graphs import DOMAIN, SHAPES, weight_ports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("optimized", type=Path)
    parser.add_argument("b10b", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    model = onnx.load(args.optimized)
    initial = {entry.name: entry for entry in model.graph.initializer}
    shapes = json.loads(args.b10b.read_text())["saved_arm_matmul_shapes"]["matmul_shapes"]
    # A traced name must have a single observed shape for the replacement.
    seen = {}
    for row in shapes:
        for name in row["nodes"]:
            seen.setdefault(name, set()).add((row["m"], row["n"], row["k"]))
    chosen = []
    for node in model.graph.node:
        observed = seen.get(node.name, ())
        if len(observed) != 1:
            continue
        (m, n, k) = next(iter(observed))
        if (m, n, k) not in SHAPES or weight_ports(node, initial, k, n) is None:
            continue
        node.op_type = "ZipformerQ2"
        node.domain = DOMAIN
        chosen.append({"name": node.name, "m": m, "n": n, "k": k})
    if not chosen:
        raise ValueError("No eligible projections")
    model.opset_import.append(onnx.helper.make_opsetid(DOMAIN, 1))
    output = args.output / "encoder-b10c.int8.onnx"
    onnx.save(model, output)
    write_json(
        args.output / "candidate.json",
        {
            "source_sha256": digest(args.optimized),
            "candidate_sha256": digest(output),
            "replacements": chosen,
            "packed_bytes": sum(row["n"] * row["k"] for row in chosen),
        },
    )


if __name__ == "__main__":
    main()
