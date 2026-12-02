"""Create matched operator probes and a diagnostic Encoder with activation outputs."""

import argparse
import copy
import json
from pathlib import Path

import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper

from edge_asr.artifacts import digest, write_json

DOMAIN = "edge_asr.b10c"
SHAPES = ((2, 1536, 768), (2, 2048, 768), (2, 2560, 768), (2, 768, 2560))
FF3 = "/feed_forward3/out_proj_8/"
SWOOSH_OPS = ("Sub", "Exp", "Add", "Log", "Equal", "Where", "Mul", "Sub_1", "Sub_2")


def save_probe(path, nodes, label, input_shape, outputs, initial=()):
    graph = h.make_graph(
        nodes, label, [h.make_tensor_value_info("x", T.FLOAT, input_shape)], outputs, list(initial)
    )
    model = h.make_model(
        graph,
        ir_version=10,
        opset_imports=[
            h.make_opsetid("", 17),
            h.make_opsetid("com.microsoft", 1),
            h.make_opsetid(DOMAIN, 1),
        ],
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)


def weight_ports(node, initial, k, n):
    if node.op_type != "DynamicQuantizeMatMul" or len(node.input) != 5:
        return None
    if not all(i in initial for i in node.input[1:]):
        return None
    w, scale, zero, bias = (initial[i] for i in node.input[1:])
    if (
        w.data_type != T.INT8
        or list(w.dims) != [k, n]
        or list(bias.dims) != [n]
        or scale.data_type != T.FLOAT
        or zero.data_type != T.INT8
        or numpy_helper.to_array(scale).size != 1
        or numpy_helper.to_array(zero).size != 1
        or int(numpy_helper.to_array(zero).item()) != 0
    ):
        return None
    return w, scale, zero, bias


def matmul_probes(model, shapes, output):
    all_nodes = {node.name: node for node in model.graph.node}
    constants = {tensor.name: tensor for tensor in model.graph.initializer}
    cases = []
    for m, n, k in SHAPES:
        matching = {
            name
            for row in shapes
            if (row["m"], row["n"], row["k"]) == (m, n, k)
            for name in row["nodes"]
        }
        for name in sorted(matching):
            node = all_nodes.get(name)
            initial = weight_ports(node, constants, k, n) if node is not None else None
            if initial is None:
                continue
            suffix = sum((case["k"], case["n"]) == (k, n) for case in cases)
            label = f"m2-n{n}-k{k}-{suffix}"
            xshape, yshape = [m, 1, k], [m, 1, n]
            out_spec = [h.make_tensor_value_info("y", T.FLOAT, yshape)]
            for arm, op, domain in (
                ("stock", "DynamicQuantizeMatMul", "com.microsoft"),
                ("candidate", "ZipformerQ2", DOMAIN),
            ):
                save_probe(
                    output / f"{label}-{arm}.onnx",
                    [h.make_node(op, ["x", *node.input[1:]], ["y"], domain=domain)],
                    label,
                    xshape,
                    out_spec,
                    initial,
                )
            save_probe(
                output / f"{label}-integer.onnx",
                [
                    h.make_node("DynamicQuantizeLinear", ["x"], ["q", "s", "z"]),
                    h.make_node(
                        "MatMulInteger", ["q", initial[0].name, "z", initial[2].name], ["i"]
                    ),
                ],
                label,
                xshape,
                [
                    h.make_tensor_value_info("i", T.INT32, yshape),
                    h.make_tensor_value_info("q", T.UINT8, xshape),
                    h.make_tensor_value_info("s", T.FLOAT, []),
                    h.make_tensor_value_info("z", T.UINT8, []),
                ],
                (initial[0], initial[2]),
            )
            (output / f"{label}.weights").write_bytes(numpy_helper.to_array(initial[0]).tobytes())
            cases.append(
                {"id": label, "kind": "int8", "k": k, "n": n, "input": node.input[0], "node": name}
            )
            if suffix == 1:
                break
        if sum((r["k"], r["n"]) == (k, n) for r in cases) != 2:
            raise ValueError(f"Insufficient real weights for M/N/K {m}/{n}/{k}")
    return cases


def swoosh_probe(model, output):
    nodes = {node.name: node for node in model.graph.node}
    constants = {tensor.name: tensor for tensor in model.graph.initializer}
    chain = [nodes[FF3 + name] for name in SWOOSH_OPS]
    source = chain[0].input[0]
    raw_output = chain[-1].output[0]
    xshape = [2, 1, 2560]
    label = "swoosh-l"
    ops = [copy.deepcopy(node) for node in chain]
    for node in ops:
        for index, name in enumerate(node.input):
            if name == source:
                node.input[index] = "x"
    ops[-1].output[0] = "y"
    initial = {port for node in ops for port in node.input if port in constants}
    output_spec = [h.make_tensor_value_info("y", T.FLOAT, xshape)]
    save_probe(
        output / f"{label}-stock.onnx",
        ops,
        label,
        xshape,
        output_spec,
        (constants[key] for key in sorted(initial)),
    )
    shift = float(numpy_helper.to_array(constants[chain[0].input[1]]).item())
    offset = float(numpy_helper.to_array(constants[chain[-1].input[1]]).item())
    save_probe(
        output / f"{label}-candidate.onnx",
        [h.make_node("Swoosh", ["x"], ["y"], domain=DOMAIN, shift=shift, offset=offset)],
        label,
        xshape,
        output_spec,
    )
    return {
        "id": label,
        "kind": "swoosh",
        "k": 2560,
        "n": 2560,
        "input": source,
        "output": raw_output,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("optimized", type=Path)
    parser.add_argument("b10b", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    shapes = json.loads(args.b10b.read_text())["saved_arm_matmul_shapes"]["matmul_shapes"]
    model = onnx.load(args.optimized)
    cases = matmul_probes(model, shapes, args.output)
    cases.append(swoosh_probe(model, args.output))
    existing = {item.name for item in model.graph.output}
    taps = {}
    for case in cases:
        name = case["input"]
        if name not in taps:
            if name in existing:
                raise ValueError(f"Unexpected existing diagnostic output {name}")
            model.graph.output.append(h.make_tensor_value_info(name, T.FLOAT, [2, 1, case["k"]]))
            taps[name] = len(model.graph.output) - 1
        case["tap"] = taps[name]
    onnx.save(model, args.output / "activation-encoder.onnx")
    (args.output / "cases.tsv").write_text(
        "".join(
            "\t".join(str(row[key]) for key in ("id", "kind", "k", "n", "tap")) + "\n"
            for row in cases
        )
    )
    write_json(
        args.output / "graph.json", {"source_sha256": digest(args.optimized), "cases": cases}
    )


if __name__ == "__main__":
    main()
