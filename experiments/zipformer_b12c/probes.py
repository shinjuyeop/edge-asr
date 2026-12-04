"""Reuse B10-C matrix cases, B11 FFNs, and their measured streaming activations."""

import argparse
import json
import shutil
from pathlib import Path

import onnx
from onnx import helper

from experiments.zipformer_b11.graphs import extract, value
from experiments.zipformer_b12c.graphs import const, convert, index_graph, int4, matched_weight

VARIANTS = (
    ("w4a8-b32", 32, False, 4),
    ("w4a8-b64", 64, False, 4),
    ("w4a8-b128", 128, False, 4),
    ("w4a8-asym64", 64, True, 4),
    ("w4af-b64", 64, False, 1),
)


def projection(case, stock, dep, fp, folder):
    graph = onnx.load(stock)
    shutil.copyfile(stock, folder / "dynamic.onnx")
    key = case["node"]
    nodes, constants, producer = dep
    node = nodes[key]
    x = producer[node.input[0]].input[0]
    y = key.removesuffix("_quant") + "_output_0"
    weight, _ = matched_weight(*fp[:2], constants, node, x, y)
    if tuple(weight.shape) != (case["k"], case["n"]) or case["input"] != x:
        raise ValueError(f"B10-C projection no longer matches: {key}")
    bias = {i.name: i for i in graph.graph.initializer}[graph.graph.node[0].input[-1]]
    site = graph.graph
    del site.node[:], site.initializer[:]
    site.initializer.append(bias)
    site.node.extend(
        [
            helper.make_node("MatMul", ["x", const(site, "source_weight", weight)], ["projected"]),
            helper.make_node("Add", ["projected", bias.name], ["y"]),
        ]
    )
    onnx.checker.check_model(graph)
    onnx.save(graph, folder / "fp32.onnx")
    for name, block, asymmetric, level in VARIANTS:
        del site.node[:], site.initializer[:]
        site.initializer.append(bias)
        site.node.extend(
            int4(site, "projection", "x", "projected", weight, block, asymmetric, level)
        )
        site.node.append(helper.make_node("Add", ["projected", bias.name], ["y"]))
        onnx.checker.check_model(graph)
        onnx.save(graph, folder / f"{name}.onnx")


def ffn(deployed, fp32, base, folder):
    nodes, _, producer = index_graph(deployed)
    up, down = [
        f"/feed_forward{base['block']}/{direction}_proj_{base['layer']}"
        for direction in ("in", "out")
    ]
    first = nodes[up + "/MatMul_quant"]
    x = value(producer[first.input[0]].input[0], [2, 1, base["k"]])
    node = nodes[down + "/Add_1"]
    y = value(node.output[0], [2, 1, base["k"]])
    original = folder / "dynamic.onnx"
    fp_output = folder / "fp32.onnx"
    extract(deployed, [x], [y], original)
    extract(fp32, [x], [y], fp_output)
    for name, block, asymmetric, level in (VARIANTS[1], VARIANTS[-1]):
        graph = onnx.load(original)
        convert(graph, onnx.load(fp_output), "stack4", "int4", block, asymmetric, level, {}, False)
        onnx.save(graph, folder / f"{name}.onnx")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in (
        "deployed",
        "fp32",
        "b10c_graphs",
        "b10c_taps",
        "b11_graphs",
        "b11_taps",
        "output",
    ):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    args.output.mkdir()
    deployed, fp32 = onnx.load(args.deployed), onnx.load(args.fp32)
    dep, fp = index_graph(deployed), index_graph(fp32)
    matrices = json.loads((args.b10c_graphs / "graph.json").read_text())["cases"]
    ffns = json.loads((args.b11_graphs / "assets.json").read_text())["ffns"]
    for case in matrices:
        if case["kind"] != "int8":
            continue
        label = case["id"]
        folder = args.output / label
        folder.mkdir()
        projection(case, args.b10c_graphs / f"{label}-stock.onnx", dep, fp, folder)
        shutil.copyfile(args.b10c_taps / f"{label}.f32", folder / "input.f32")
    for case in ffns:
        label = f"ffn-{case['id']}"
        folder = args.output / label
        folder.mkdir()
        ffn(deployed, fp32, case, folder)
        shutil.copyfile(args.b11_taps / f"{label}-x.f32", folder / "input.f32")


if __name__ == "__main__":
    main()
