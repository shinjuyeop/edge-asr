"""원본 Conv와 체크포인트의 FFN을 고정 batch 1 FP32 그래프로 표현한다."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh


def value(name, shape):
    return h.make_tensor_value_info(name, T.FLOAT, shape)


class Graph:
    def __init__(self):
        self.nodes = []
        self.weights = []

    def weight(self, name, data):
        self.weights.append(nh.from_array(np.asarray(data, dtype=np.float32), name))
        return name

    def op(self, kind, name, *inputs, **attrs):
        self.nodes.append(h.make_node(kind, inputs, [name], name=name, **attrs))
        return name

    def swoosh(self, x, channels, shift, offset):
        # 같은 채널별 1x1 affine으로 shift와 음수 기울기를 명시한다.
        def affine(name, scale, bias):
            return self.op(
                "Conv",
                name,
                x,
                self.weight(name + "w", np.full((channels, 1, 1, 1), scale)),
                self.weight(name + "b", np.full(channels, bias)),
                group=channels,
                kernel_shape=[1, 1],
            )

        soft = self.op("Softplus", x + "soft", affine(x + "shift", 1, -shift))
        return self.op("Add", x + "swoosh", soft, affine(x + "linear", -0.08, -offset))

    def save(self, path, input_shape, output_shape):
        graph = h.make_graph(
            self.nodes,
            path.stem,
            [value("input", input_shape)],
            [value(self.nodes[-1].output[0], output_shape)],
            self.weights,
        )
        model = h.make_model(graph, ir_version=8, opset_imports=[h.make_opsetid("", 13)])
        onnx.checker.check_model(model, full_check=True)
        onnx.save(model, path)


def build(directory):
    source = next(
        Path("models/asr-comparison-20261127-01/zipformer-174m-320ms").glob("encoder*.onnx")
    )
    model = onnx.load(source)
    partitions = json.loads(
        Path("results/summaries/zipformer-b2-encoder-20261130.json").read_text()
    )["partitions"]
    weights = np.load(directory / "checkpoint-parts.npz")
    g = Graph()
    x = "input"
    for idx in [0, 4, 7]:
        prefix = f"encoder_embed.conv.{idx}"
        conv = next(
            n for n in model.graph.node if n.op_type == "Conv" and n.input[1] == prefix + ".weight"
        )
        attrs = {a.name: h.get_attribute_value(a) for a in conv.attribute}
        x = g.op(
            "Conv",
            f"conv{idx}",
            x,
            g.weight(prefix + "w", weights[prefix + ".weight"]),
            g.weight(prefix + "b", weights[prefix + ".bias"]),
            **attrs,
        )
        x = g.swoosh(x, weights[prefix + ".bias"].size, 1, 0.3132617)
    g.save(directory / "a2.onnx", [1, 1, 45, 80], [1, 128, 19, 19])
    for name, stack, time, dim in [("bs", 0, 16, 192), ("bc", 3, 2, 768)]:
        g = Graph()
        prefix = (
            f"encoder.encoders.{stack}." + ("encoder." if stack else "") + "layers.0.feed_forward1."
        )
        x = "input"
        for layer in ["in_proj", "out_proj"]:
            w = weights[prefix + layer + ".weight"][:, :, None, None]
            b = weights[prefix + layer + ".bias"]
            x = g.op(
                "Conv",
                layer,
                x,
                g.weight(layer + "w", w),
                g.weight(layer + "b", b),
                kernel_shape=[1, 1],
            )
            if layer == "in_proj":
                x = g.swoosh(x, len(b), 4, 0.035)
        g.save(directory / (name + ".onnx"), [1, dim, time, 1], [1, dim, time, 1])
    # B0 원본 양자화/그래프 결합을 유지하는 단독 CPU 경계.
    selection = {"bs": "B-ffn-stack0-first", "bc": "B-ffn-stack3-first", "a3": "A-full-subsampling"}
    selection["a3p"] = "A-full-subsampling"
    for name, key in selection.items():
        spec = partitions[key]
        stops = set(spec["inputs"])
        output_shapes = {k: v[1] for k, v in spec["outputs"].items()}
        if name == "a3p":
            output_shapes = {"/out/Add_output_0": [1, 16, 192], "new_embed_states": [1, 128, 3, 19]}
        required = set(output_shapes)
        nodes = []
        for node in reversed(model.graph.node):
            if required.intersection(node.output) - stops:
                nodes.append(node)
                required.update(node.input)
        tensors = [w for w in model.graph.initializer if w.name in required]
        inputs = [value(k, v[1]) for k, v in spec["inputs"].items()]
        outputs = [value(k, shape) for k, shape in output_shapes.items()]
        graph = h.make_graph(list(reversed(nodes)), name, inputs, outputs, tensors)
        extracted = h.make_model(
            graph, ir_version=model.ir_version, opset_imports=model.opset_import
        )
        onnx.checker.check_model(extracted, full_check=True)
        onnx.save(extracted, directory / (name + "-b0.onnx"))
        if name == "a3":
            replaced = []
            for node in extracted.graph.node:
                if node.name == "/out/MatMul_quant":
                    replaced.append(
                        h.make_node(
                            "MatMul",
                            ["/Reshape_output_0", "projection"],
                            ["/out/MatMul_output_0"],
                            name="projection",
                        )
                    )
                elif node.name.startswith(("/out/MatMul", "/Reshape_output_0_QuantizeLinear")):
                    continue
                else:
                    replaced.append(node)
            del extracted.graph.node[:]
            extracted.graph.node.extend(replaced)
            extracted.graph.initializer.append(
                nh.from_array(weights["encoder_embed.out.weight"].T.copy(), "projection")
            )
            onnx.checker.check_model(extracted, full_check=True)
            onnx.save(extracted, directory / "a3.onnx")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    build(parser.parse_args().directory)
