"""Replace named FFN projections of the deployment graph from matched FP32 weights."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.capi._pybind_state import quantize_matmul_4bits

from edge_asr.artifacts import digest, write_json

FFN = re.compile(r"/feed_forward([123])/(?:in|out)_proj(?:_(\d+))?/MatMul$")
SCOPES = {
    "subset": (8, 13, {3}),
    "stack4": (8, 13, {1, 2, 3}),
    "stack34": (4, 13, {1, 2, 3}),
    "stack45": (8, 17, {1, 2, 3}),
    "stack345": (4, 17, {1, 2, 3}),
    "all": (0, 19, {1, 2, 3}),
}
FORMATS = ("int4", "qdq", "qoperator", "integer", "fp32")


def selected(name, scope):
    match = FFN.fullmatch(name)
    if not match:
        return False
    ff, index = int(match[1]), int(match[2] or 0)
    start, end, ffs = SCOPES[scope]
    return start <= index < end and ff in ffs


def array(value):
    return numpy_helper.to_array(value)


def const(graph, name, value, dtype=None):
    graph.initializer.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), name))
    return name


def int4(graph, name, x, y, weight, block, asymmetric, level):
    k, n = weight.shape
    blocks = (k + block - 1) // block
    padded = np.pad(weight, ((0, blocks * block - k), (0, 0)))
    packed = np.zeros((n, blocks, block // 2), np.uint8)
    scale = np.zeros((n, blocks), np.float32)
    zero = np.zeros((n, (blocks + 1) // 2), np.uint8)
    quantize_matmul_4bits(packed, padded, scale, zero, block, n, k, not asymmetric)
    inputs = [x, const(graph, name + ".packed", packed), const(graph, name + ".scale", scale)]
    if asymmetric:
        inputs.append(const(graph, name + ".zero", zero))
    return [
        helper.make_node(
            "MatMulNBits",
            inputs,
            [y],
            name=name,
            domain="com.microsoft",
            K=k,
            N=n,
            bits=4,
            block_size=block,
            accuracy_level=level,
        )
    ]


def uint8_params(bounds):
    lo, hi = min(0, bounds[0]), max(0, bounds[1])
    if not np.isfinite([lo, hi]).all():
        raise ValueError("Nonfinite calibration")
    scale = np.float32((hi - lo) / 255 if hi > lo else 1.0)
    zero = np.uint8(np.clip(np.rint(-lo / float(scale)), 0, 255))
    return scale, zero


def static(graph, name, x, y, weight, deployed_weight, ranges, mode, per_channel):
    def op(op_type, suffix, inputs, output, **attrs):
        return helper.make_node(op_type, inputs, [output], name=name + suffix, **attrs)

    def params(port, suffix):
        scale, zero = uint8_params(ranges[port])
        return (
            scale,
            const(graph, name + suffix + ".scale", scale),
            const(graph, name + suffix + ".zero", zero),
        )

    w, scale, zero = deployed_weight
    if per_channel:
        scale = np.maximum(np.max(np.abs(weight), axis=0) / 127, np.finfo(np.float32).tiny)
        w = np.clip(np.rint(weight / scale), -127, 127).astype(np.int8)
        zero = np.zeros(weight.shape[1], np.int8)
    wname, ws, wz = [
        const(graph, name + ".w" + suffix, value)
        for suffix, value in [(".q", w), (".s", scale), (".z", zero)]
    ]
    xscale, xs, xz = params(x, ".x")
    xq = name + ".x.q"
    nodes = [op("QuantizeLinear", ".x.quant", [x, xs, xz], xq)]
    if mode == "integer":
        accum, scaled = name + ".accum", name + ".scaled"
        nodes.extend(
            [
                op("MatMulInteger", ".integer", [xq, wname, xz, wz], accum),
                op("Cast", ".float", [accum], scaled, to=TensorProto.FLOAT),
                op(
                    "Mul",
                    ".rescale",
                    [scaled, const(graph, name + ".rescale.coeff", scale * xscale)],
                    y,
                ),
            ]
        )
        return nodes
    _, ys, yz = params(y, ".y")
    yq = name + ".y.q"
    if mode == "qoperator":
        nodes.append(op("QLinearMatMul", ".matmul", [xq, xs, xz, wname, ws, wz, ys, yz], yq))
    else:
        xd, wd, yf = name + ".xd", name + ".wd", name + ".yf"
        nodes.extend(
            [
                op("DequantizeLinear", ".x.dequant", [xq, xs, xz], xd),
                op(
                    "DequantizeLinear",
                    ".w.dequant",
                    [wname, ws, wz],
                    wd,
                    **({"axis": 1} if per_channel else {}),
                ),
                op("MatMul", ".matmul", [xd, wd], yf),
                op("QuantizeLinear", ".y.quant", [yf, ys, yz], yq),
            ]
        )
    nodes.append(op("DequantizeLinear", ".y.dequant", [yq, ys, yz], y))
    return nodes


def index_graph(model):
    nodes = {node.name: node for node in model.graph.node}
    constants = {value.name: value for value in model.graph.initializer}
    producer = {port: node for node in model.graph.node for port in node.output}
    return nodes, constants, producer


def matched_weight(fp_nodes, fp_const, deployed_const, node, x, y):
    float_node = fp_nodes[node.name.removesuffix("_quant")]
    if float_node.op_type != "MatMul" or float_node.input[0] != x or float_node.output[0] != y:
        raise ValueError(f"FP32 projection boundary changed: {node.name}")
    weight = np.ascontiguousarray(array(fp_const[float_node.input[1]]))
    stored = array(deployed_const[node.input[1]])
    scale = array(deployed_const[node.input[1].removesuffix("_quantized") + "_scale"])
    zero = array(deployed_const[node.input[3]])
    expected = np.clip(np.rint(weight / scale) + zero, -127, 127).astype(np.int8)
    if stored.dtype != np.int8 or np.any(zero) or not np.array_equal(stored, expected):
        raise ValueError(f"Original FP32 weight does not recover deployed INT8: {node.name}")
    return weight, (stored, scale, zero)


def convert(deployed, fp32, scope, mode, block, asymmetric, level, ranges, per_channel):
    nodes, constants, producer = index_graph(deployed)
    fp_nodes, fp_const, _ = index_graph(fp32)
    replace, remove, report = {}, set(), {}
    for name, node in nodes.items():
        base = name.removesuffix("_quant")
        if node.op_type != "MatMulInteger" or not selected(base, scope):
            continue
        source = producer[node.input[0]]
        output = nodes[name + "_output_scale_mul"]
        scale_mul = nodes[name + "_scales_mul"]
        cast = producer[output.input[0]]
        if (
            source.op_type != "DynamicQuantizeLinear"
            or cast.op_type != "Cast"
            or cast.input[0] != node.output[0]
            or output.input[1] != scale_mul.output[0]
        ):
            raise ValueError(f"Unrecognized dynamic quantization chain: {name}")
        x, y = source.input[0], output.output[0]
        weight, stored = matched_weight(fp_nodes, fp_const, constants, node, x, y)
        if mode == "int4":
            replacement = int4(deployed.graph, base, x, y, weight, block, asymmetric, level)
        elif mode == "fp32":
            w = const(deployed.graph, base + ".weight", weight)
            replacement = [helper.make_node("MatMul", [x, w], [y], name=base)]
        else:
            replacement = static(
                deployed.graph, base, x, y, weight, stored, ranges, mode, per_channel
            )
        replace[name] = replacement
        remove.update((output.name, scale_mul.name, cast.name))
        report[base] = {"input": x, "output": y, "weight_shape": list(weight.shape)}
    expected = sum(selected(name, scope) for name in fp_nodes)
    if len(report) != expected or not expected:
        raise ValueError(f"Incomplete FFN coverage: {len(report)} != {expected}")
    updated = [
        new
        for node in deployed.graph.node
        if node.name not in remove
        for new in replace.get(node.name, [node])
    ]
    live = {port for node in updated for port in node.input}
    updated = [
        node
        for node in updated
        if not (node.op_type == "DynamicQuantizeLinear" and live.isdisjoint(node.output))
    ]
    live = {port for node in updated for port in node.input}
    live.update(port.name for port in deployed.graph.output)
    retained = [
        initializer for initializer in deployed.graph.initializer if initializer.name in live
    ]
    del deployed.graph.node[:], deployed.graph.initializer[:]
    deployed.graph.node.extend(updated)
    deployed.graph.initializer.extend(retained)
    if mode == "int4" and "com.microsoft" not in {x.domain for x in deployed.opset_import}:
        deployed.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    onnx.checker.check_model(deployed)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("deployed", "fp32", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--scope", choices=SCOPES, required=True)
    cli.add_argument("--format", choices=FORMATS, required=True)
    cli.add_argument("--block", type=int, choices=(16, 32, 64, 128), default=64)
    cli.add_argument("--level", type=int, choices=(1, 4), default=4)
    cli.add_argument("--asymmetric", action="store_true")
    cli.add_argument("--per-channel", action="store_true")
    cli.add_argument("--ranges", type=Path)
    args = cli.parse_args()
    if args.output.exists() or (args.format in ("qdq", "qoperator", "integer") and not args.ranges):
        raise ValueError("Use a new output and supply streaming ranges for static quantization")
    graph = onnx.load(args.deployed)
    before = Counter(node.op_type for node in graph.graph.node)
    ranges = {}
    if args.ranges:
        calibration = json.loads(args.ranges.read_text())
        if calibration["encoder_sha256"] != digest(args.deployed):
            raise ValueError("Calibration Encoder hash differs from the deployed input")
        ranges = calibration["ranges"]
    layers = convert(
        graph,
        onnx.load(args.fp32),
        args.scope,
        args.format,
        args.block,
        args.asymmetric,
        args.level,
        ranges,
        args.per_channel,
    )
    onnx.save(graph, args.output)
    write_json(
        args.output.with_suffix(".json"),
        {
            "format": args.format,
            "block": args.block,
            "accuracy_level": args.level,
            "scope": args.scope,
            "asymmetric": args.asymmetric,
            "per_channel": args.per_channel,
            "deployed_sha256": digest(args.deployed),
            "fp32_sha256": digest(args.fp32),
            "calibration_sha256": digest(args.ranges) if args.ranges else None,
            "onnx_sha256": digest(args.output),
            "asset_bytes": args.output.stat().st_size,
            "operations_before": dict(before),
            "operations_after": dict(Counter(node.op_type for node in graph.graph.node)),
            "layers": layers,
        },
    )


if __name__ == "__main__":
    main()
