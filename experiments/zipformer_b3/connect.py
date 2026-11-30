"""운영 B0에서 선택한 연속 경계만 상주 장치 호출로 치환한다."""

import argparse
from collections import defaultdict
from pathlib import Path

import onnx
from onnx import helper

FEATURE = "/Slice_3_output_0"
PARTS = {
    "a2": (["x"], ["/conv/conv.9/Sub_3_output_0"]),
    "a3n": (["x", "embed_states"], [FEATURE, "new_embed_states"]),
    "a3p": (["x", "embed_states"], ["/out/Add_output_0", "new_embed_states"]),
    "bc": (["/downsample_2/ReduceSum_output_0"], ["/feed_forward1/out_proj_8/Add_1_output_0"]),
    "bs": ([FEATURE], ["/feed_forward1/out_proj/Add_1_output_0"]),
}


def connect(directory, parts):
    if len(parts) != len(set(parts)) or sum(p.startswith("a") for p in parts) > 1:
        raise ValueError("중복되거나 겹치는 경계")
    source = Path("models/asr-comparison-20261127-01/zipformer-174m-320ms")
    m = onnx.load(next(source.glob("encoder*.onnx")))
    graph = m.graph
    producer = {x: i for i, node in enumerate(graph.node) for x in node.output}
    insert = defaultdict(list)
    replaced = set()
    for name in parts:
        args, outputs = PARTS[name]
        assert all(arg in producer or arg in {v.name for v in graph.input} for arg in args)
        pos = max(producer.get(x, -1) for x in args)
        insert[pos].append(
            helper.make_node(name, args, outputs, name="b3_" + name, domain="edge_asr.b3")
        )
        replaced.update(outputs)
    nodes = list(insert[-1])
    for i, node in enumerate(graph.node):
        if not replaced.intersection(node.output):
            nodes.append(node)
        nodes.extend(insert[i])
    required = {value.name for value in graph.output}
    kept = []
    for node in reversed(nodes):
        if required.intersection(node.output):
            kept.append(node)
            required.update(node.input)
    assert {node.op_type for node in kept if node.domain == "edge_asr.b3"} == set(parts)
    weights = [w for w in graph.initializer if w.name in required]
    del graph.initializer[:]
    graph.initializer.extend(weights)
    del graph.node[:]
    graph.node.extend(reversed(kept))
    m.opset_import.append(helper.make_opsetid("edge_asr.b3", 1))
    onnx.checker.check_model(m)
    name = "-".join(parts)
    encoder = directory / f"encoder-{name}.onnx"
    onnx.save(m, encoder)
    text = Path("configs/zipformer/b0.toml").read_text()
    original = next(source.glob("encoder*.onnx")).name
    (directory / f"{name}.toml").write_text(
        text.replace(original, str(Path("../..") / directory.name / encoder.name))
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("parts", choices=PARTS, nargs="+")
    args = cli.parse_args()
    connect(args.directory, args.parts)
