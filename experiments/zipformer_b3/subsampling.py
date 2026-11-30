"""전체 subsampling의 고정 모양·상태 경계를 export한다."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from graphs import Graph, value
from onnx import helper as h
from onnx import numpy_helper as nh


def build(directory):
    stem = onnx.load(directory / "a2.onnx")
    weights = np.load(directory / "checkpoint-parts.npz")
    g = Graph()
    g.nodes.extend(stem.graph.node)
    g.weights.extend(stem.graph.initializer)
    x = stem.graph.output[0].name

    def crop(name, x, start, stop):
        keys = []
        for label, num in [("start", start), ("end", stop), ("axis", 2), ("step", 1)]:
            keys.append(name + label)
            g.weights.append(nh.from_array(np.array([num], np.int64), keys[-1]))
        return g.op("Slice", name, x, *keys)

    def conv(name, src, module, **kwargs):
        prefix = "encoder_embed." + module
        w = weights[prefix + ".weight"]
        if name == "projection":
            w = w.reshape(192, 128, 1, 19)
        return g.op(
            "Conv",
            name,
            src,
            g.weight(name + "w", w),
            g.weight(name + "b", weights[prefix + ".bias"]),
            kernel_shape=list(w.shape[2:]),
            **kwargs,
        )

    carry = crop("carry", x, 13, 16)
    skip = crop("skip", x, 0, 16)
    joined = g.op("Concat", "history", "cache", x, axis=2)
    depth = conv("depth", joined, "convnext.depthwise_conv", pads=[0, 3, 0, 3], group=128)
    hidden = conv("expand", depth, "convnext.pointwise_conv1")
    hidden = g.swoosh(hidden, 384, 4, 0.035)
    mixed = conv("reduce", hidden, "convnext.pointwise_conv2")
    projected = conv("projection", g.op("Add", "residual", skip, mixed), "out")

    def save(name, out):
        graph = h.make_graph(
            g.nodes,
            name,
            [value("input", [1, 1, 45, 80]), value("cache", [1, 128, 3, 19])],
            [value(out, [1, 192, 16, 1]), value(carry, [1, 128, 3, 19])],
            g.weights,
        )
        model = h.make_model(graph, ir_version=8, opset_imports=[h.make_opsetid("", 13)])
        onnx.checker.check_model(model, full_check=True)
        onnx.save(model, directory / (name + ".onnx"))

    save("a3p", projected)
    bias = g.weight("norm_bias", weights["encoder_embed.out_norm.bias"].reshape(1, 192, 1, 1))
    delta = g.op("Sub", "centered", projected, bias)
    square = g.op("Mul", "square", delta, delta)
    mean = g.op("ReduceMean", "mean", square, axes=[1], keepdims=1)
    scale = g.weight("scale", np.exp(weights["encoder_embed.out_norm.log_scale"]))
    inv = g.op("Div", "inverse", scale, g.op("Sqrt", "rms", mean))
    save("a3n", g.op("Mul", "normalized", projected, inv))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    build(cli.parse_args().directory)
