"""Extract the deployed Stack 4 and eight actual FFNs, preserving quantized weights."""

import argparse
import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

from edge_asr.artifacts import digest, write_json
from experiments.zipformer_b10c.graphs import weight_ports

B2 = Path("results/summaries/zipformer-b2-encoder-20261130.json")
FFNS = ((3, 8), (3, 9), (3, 10), (3, 11), (3, 12), (2, 8), (2, 9), (2, 10))


def value(name, shape, dtype=T.FLOAT):
    return h.make_tensor_value_info(name, dtype, shape)


def ports(names, known):
    return [known[name] for name in names if name]


def fixed(port):
    port = copy.deepcopy(port)
    for dim in port.type.tensor_type.shape.dim:
        if dim.HasField("dim_param"):
            if dim.dim_param != "N":
                raise ValueError(f"Unrecognized dimension: {dim.dim_param}")
            dim.dim_value = 1
    return port


def extract(model, inputs, outputs, path):
    boundary = {port.name for port in inputs}
    needed = {port.name for port in outputs}
    selected = []
    for node in reversed(model.graph.node):
        if (needed - boundary).intersection(node.output):
            selected.append(node)
            needed.update(node.input)
    inputs = [port for port in inputs if port.name in needed]
    constants = [init for init in model.graph.initializer if init.name in needed]
    root = needed - {t for node in selected for t in node.output} - {""}
    if root != {p.name for p in [*inputs, *constants]}:
        raise ValueError(
            f"Unresolved inputs for {path}: {root - {p.name for p in inputs + constants}}"
        )
    graph = h.make_graph(list(reversed(selected)), path.stem, inputs, outputs, constants)
    result = h.make_model(graph, ir_version=model.ir_version, opset_imports=model.opset_import)
    onnx.checker.check_model(result)
    onnx.save(result, path)
    return result


def projection(nodes, constants, weights, index, tag):
    node = nodes[tag + "/MatMul_quant"]
    n = constants[node.input[-1]].dims[0]
    k = constants[node.input[1]].dims[0]
    selected = weight_ports(node, constants, k, n)
    if selected is None:
        raise ValueError(f"Unsupported quantization: {node.name}")
    w, scale, _, bias = map(nh.to_array, selected)
    (weights / f"{index}.i8").write_bytes(np.ascontiguousarray(w.T).tobytes())
    (weights / f"{index}.f32").write_bytes(np.concatenate((scale.reshape(1), bias)).tobytes())
    return node, k, n


def model_assets(stock, original, output):
    model = onnx.load(stock)
    deployed = onnx.load(original)
    original_nodes = {node.name: node for node in deployed.graph.node}
    nodes = {node.name: node for node in model.graph.node}
    constants = {init.name: init for init in model.graph.initializer}
    known = {p.name: fixed(p) for p in model.graph.input}
    for port in list(model.graph.output)[1:]:
        source = known[port.name.removeprefix("new_")].type.tensor_type
        known[port.name] = value(
            port.name, [dim.dim_value for dim in source.shape.dim], source.elem_type
        )
    taps = {}
    ffn_cases = []
    taps_lines = []
    for index, (ff, layer) in enumerate(FFNS):
        folder = output / f"ffn-{index}"
        folder.mkdir()
        prefix = f"/feed_forward{ff}"
        lhs, k, n = projection(nodes, constants, folder, "in", f"{prefix}/in_proj_{layer}")
        out_tag = f"{prefix}/out_proj_{layer}"
        rhs, rhs_k, rhs_n = projection(nodes, constants, folder, "out", out_tag)
        if (k, n) != (rhs_n, rhs_k):
            raise ValueError("FFN projection shapes disagree")
        x, y = value(lhs.input[0], [2, 1, k]), value(rhs.output[0], [2, 1, rhs_n])
        swoosh_in = value(lhs.output[0], [2, 1, n])
        swoosh_out = value(rhs.input[0], [2, 1, n])
        extract(model, [x], [y], folder / "ffn.onnx")
        extract(model, [swoosh_in], [swoosh_out], folder / "swoosh.onnx")
        shift = nh.to_array(constants[nodes[out_tag + "/Sub"].input[1]]).item()
        offset = nh.to_array(constants[nodes[out_tag + "/Sub_2"].input[1]]).item()
        ffn_cases.append(
            {
                "id": index,
                "block": ff,
                "layer": layer,
                "k": k,
                "n": n,
                "shift": shift,
                "offset": offset,
            }
        )
        (folder / "dims.txt").write_text(f"{k} {n} {shift:.10g} {offset:.10g}\n")
        taps[x.name] = x
        taps[y.name] = y
        taps_lines.append(f"ffn-{index} {x.name} {y.name}\n")
        if index == 0:
            taps[swoosh_in.name] = swoosh_in
            (output / "b10c-reused-port.txt").write_text(swoosh_in.name + "\n")
            # Use original ONNX quantization representation for the pnnx compatibility probe.
            original_in = original_nodes[lhs.name]
            original_out = original_nodes[out_tag + "/Add_1"]
            if original_in.op_type != "MatMulInteger" or original_out.op_type != "Add":
                raise ValueError("Original quantization graph changed")
            original_result = extract(
                deployed, [x], [value(original_out.output[0], [2, 1, k])], folder / "original.onnx"
            )
            if Counter(node.op_type for node in original_result.graph.node)["MatMulInteger"] != 2:
                raise ValueError("Original FFN must contain both projections")
    spec = json.loads(B2.read_text())["stacks"][3]
    stack_in = value(spec["in"], spec["in_shape"][1])
    stack_out = value(spec["out"], spec["out_shape"][1])
    mask = value("/Slice_2_output_0", [1, 128], T.BOOL)
    feature = known["x"]
    state = ["processed_lens", *spec["cache_names"]]
    ports_out = [stack_out, *ports(["new_" + name for name in state], known)]
    result = extract(
        model, [stack_in, mask, feature, *ports(state, known)], ports_out, output / "stack4.onnx"
    )
    for port in [*result.graph.input, *result.graph.output]:
        if port.name not in known:
            taps[port.name] = port
    for port in taps.values():
        model.graph.output.append(port)
    onnx.save(model, output / "capture.onnx")
    (output / "taps.txt").write_text("".join(taps_lines))
    write_json(
        output / "assets.json",
        {
            "deployed_sha256": digest(original),
            "optimized_sha256": digest(stock),
            "ffns": ffn_cases,
            "stack": {
                "source": spec,
                "ops": dict(Counter(node.op_type for node in result.graph.node)),
                "inputs": [port.name for port in result.graph.input],
                "outputs": [port.name for port in result.graph.output],
            },
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    model_assets(args.stock, args.original, args.output)


if __name__ == "__main__":
    main()
