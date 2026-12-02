"""Inspect the transducer ABI and compare source and re-exported quantized tensors."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import onnx
from onnx import numpy_helper

from edge_asr.artifacts import digest


def weight_hashes(model):
    result = Counter()
    for entry in model.graph.initializer:
        if entry.data_type not in (onnx.TensorProto.INT8, onnx.TensorProto.UINT8):
            continue
        raw = numpy_helper.to_array(entry)
        key = (entry.data_type, tuple(raw.shape), hashlib.sha256(raw.tobytes()).hexdigest())
        result[key] += 1
    return result


def ports(nodes):
    return {
        node.name: {
            "type": node.type.tensor_type.elem_type,
            "shape": [x.dim_value or x.dim_param for x in node.type.tensor_type.shape.dim],
        }
        for node in nodes
    }


def inspect(root):
    model_files = {}
    weights = {}
    for name in ("encoder", "decoder", "joiner"):
        matches = list(root.glob(f"{name}*.int8.onnx"))
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one INT8 file of type {name} at {root}")
        path = matches[0]
        m = onnx.load(path)
        weights[name] = weight_hashes(m)
        model_files[name] = {
            "sha256": digest(path),
            "metadata": {x.key: x.value for x in m.metadata_props},
            "opsets": {x.domain: x.version for x in m.opset_import},
            "producer": [m.producer_name, m.producer_version],
            "ops": dict(Counter(x.op_type for x in m.graph.node)),
            "int8_tensor_count": weights[name].total(),
            "inputs": ports(m.graph.input),
            "outputs": ports(m.graph.output),
            "bytes": path.stat().st_size,
        }
    model_files["tokens_sha256"] = digest(root / "tokens.txt")
    return model_files, weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("exports", type=Path, nargs="+")
    args = parser.parse_args()
    stock, stock_weights = inspect(args.stock)
    report = {"deployed_320": stock, "exports": {}}
    for path in args.exports:
        candidate, candidate_weights = inspect(path)
        report["exports"][path.name] = {
            **candidate,
            "tokens_equal": stock["tokens_sha256"] == candidate["tokens_sha256"],
            "component_file_sha256_equal": {
                key: stock[key]["sha256"] == candidate[key]["sha256"] for key in stock_weights
            },
            "int8_tensor_payloads_matching_deployed": {
                key: (stock_weights[key] & candidate_weights[key]).total() for key in stock_weights
            },
            "export_receipt": json.loads((path / "export.json").read_text()),
        }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
