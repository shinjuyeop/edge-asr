"""운영 B0 INT8 Encoder 그래프에서 선택한 연속 경계만 B6-A Hailo custom op 노드로 치환하고,
대체된 CPU 연산이 shape 참조 등으로 잔류하지 않았는지 검증한다."""

import argparse
import os
from collections import defaultdict
from pathlib import Path

import onnx
from onnx import TensorProto as T
from onnx import helper


def _layer_caches(gidxs):
    ins = [
        f"cached_{k}_{g}"
        for g in gidxs
        for k in ["key", "nonlin_attn", "val1", "val2", "conv1", "conv2"]
    ]
    outs = [
        f"new_cached_{k}_{g}"
        for g in gidxs
        for k in ["key", "nonlin_attn", "val1", "val2", "conv1", "conv2"]
    ]
    return ins, outs


PARTS = {
    "a3n": (
        ["x", "embed_states"],
        ["/Slice_3_output_0", "new_embed_states"],
        ["/conv/conv.0/Conv", "/out/MatMul_quant"],
    ),
    "s1_l0": (
        ["/Slice_3_output_0", "/Slice_2_output_0"] + _layer_caches([0])[0],
        ["/bypass/Add_output_0"] + _layer_caches([0])[1],
        ["/feed_forward1/in_proj/MatMul_quant", "/Softmax"],
    ),
    "s1_full": (
        ["/Slice_3_output_0", "/Slice_2_output_0"] + _layer_caches([0, 1])[0],
        ["/bypass_1/Add_output_0"] + _layer_caches([0, 1])[1],
        [
            "/feed_forward1/in_proj/MatMul_quant",
            "/feed_forward1/in_proj_1/MatMul_quant",
            "/Softmax",
            "/Softmax_1",
        ],
    ),
    "s2_full": (
        ["/downsample/ReduceSum_output_0", "/Slice_2_output_0"] + _layer_caches([2, 3])[0],
        ["/bypass_3/Add_output_0"] + _layer_caches([2, 3])[1],
        [
            "/feed_forward1/in_proj_2/MatMul_quant",
            "/feed_forward1/in_proj_3/MatMul_quant",
            "/Softmax_2",
            "/Softmax_3",
        ],
    ),
    "s3_l0": (
        ["/downsample_1/ReduceSum_output_0", "/Slice_2_output_0"] + _layer_caches([4])[0],
        ["/bypass_4/Add_output_0"] + _layer_caches([4])[1],
        ["/feed_forward1/in_proj_4/MatMul_quant", "/Softmax_4"],
    ),
    "s4_l0": (
        ["/downsample_2/ReduceSum_output_0", "/Slice_2_output_0"] + _layer_caches([8])[0],
        ["/bypass_8/Add_output_0"] + _layer_caches([8])[1],
        ["/feed_forward1/in_proj_8/MatMul_quant", "/Softmax_8"],
    ),
    "h4_a3n_s1": (
        ["x", "embed_states", "/Slice_2_output_0"] + _layer_caches([0, 1])[0],
        ["/bypass_1/Add_output_0", "new_embed_states"] + _layer_caches([0, 1])[1],
        [
            "/conv/conv.0/Conv",
            "/out/MatMul_quant",
            "/feed_forward1/in_proj/MatMul_quant",
            "/feed_forward1/in_proj_1/MatMul_quant",
            "/Softmax",
            "/Softmax_1",
        ],
    ),
    "h4_a3n_ffn1": (
        ["x", "embed_states"],
        ["/Slice_3_output_0", "new_embed_states", "/Add_6_output_0"],
        [
            "/conv/conv.0/Conv",
            "/out/MatMul_quant",
            "/feed_forward1/in_proj/MatMul_quant",
            "/feed_forward1/out_proj/MatMul_quant",
        ],
    ),
    "h4_a3n_a16stem_ffn1": (
        ["x", "embed_states"],
        ["/Slice_3_output_0", "new_embed_states", "/Add_6_output_0"],
        [
            "/conv/conv.0/Conv",
            "/out/MatMul_quant",
            "/feed_forward1/in_proj/MatMul_quant",
            "/feed_forward1/out_proj/MatMul_quant",
        ],
    ),
    "s3_l0_tail2": (
        ["/downsample_1/ReduceSum_output_0", "/Add_106_output_0", "cached_conv2_4"],
        ["/bypass_4/Add_output_0", "new_cached_conv2_4"],
        [
            "/in_proj_29/MatMul_quant",
            "/feed_forward3/in_proj_4/MatMul_quant",
            "/feed_forward3/out_proj_4/MatMul_quant",
        ],
    ),
    "s4_l0_tail2": (
        ["/downsample_2/ReduceSum_output_0", "/Add_194_output_0", "cached_conv2_8"],
        ["/bypass_8/Add_output_0", "new_cached_conv2_8"],
        [
            "/in_proj_53/MatMul_quant",
            "/feed_forward3/in_proj_8/MatMul_quant",
            "/feed_forward3/out_proj_8/MatMul_quant",
        ],
    ),
}


def connect(directory: Path, parts: list[str], suffix: str = ""):
    source = Path("models/asr-comparison-20261127-01/zipformer-174m-320ms")
    enc_src = next(source.glob("encoder*.onnx"))
    m = onnx.load(enc_src)
    g = m.graph
    orig_nodes = len(g.node)

    producer = {x: i for i, node in enumerate(g.node) for x in node.output}
    graph_inputs = {v.name for v in g.input}
    insert = defaultdict(list)
    replaced = set()
    forbidden_after = []

    for name in parts:
        args, outs, forbid = PARTS[name]
        assert all(a in producer or a in graph_inputs for a in args), f"Missing input in {name}"
        pos = max(producer.get(a, -1) for a in args)
        insert[pos].append(
            helper.make_node(name, args, outs, name=f"b6a_{name}", domain="edge_asr.b6a")
        )
        replaced.update(outs)
        forbidden_after.extend(forbid)

    # /Shape_6 reads /out_norm/Mul_1_output_0 shape [1, 16, 192] for downstream masks; replace with constant when subsampling is offloaded!
    if any(p in parts for p in ("a3n", "h4_a3n_s1", "h4_a3n_ffn1", "h4_a3n_a16stem_ffn1")):
        sr = next(n for n in g.node if n.name == "/Shape_6")
        assert sr.op_type == "Shape" and list(sr.input) == ["/out_norm/Mul_1_output_0"]
        g.initializer.append(helper.make_tensor(sr.output[0], T.INT64, [3], [1, 16, 192]))
        replaced.add(sr.output[0])

    # Also check if any Shape node reads an intermediate tensor inside replaced stack 1 (e.g. /bypass_1/Add_output_0 is preserved as output!)
    nodes = list(insert[-1])
    for i, node in enumerate(g.node):
        if not replaced.intersection(node.output):
            nodes.append(node)
        nodes.extend(insert[i])

    required = {v.name for v in g.output}
    kept = []
    for node in reversed(nodes):
        if required.intersection(node.output):
            kept.append(node)
            required.update(node.input)
    kept.reverse()

    kept_names = {n.name for n in kept}
    leaked = [fn for fn in forbidden_after if fn in kept_names]
    if leaked:
        raise RuntimeError(
            f"Replaced CPU nodes still alive in graph (shape reference leak?): {leaked}"
        )

    assert {n.op_type for n in kept if n.domain == "edge_asr.b6a"} == set(parts)
    weights = [w for w in g.initializer if w.name in required]
    del g.initializer[:]
    g.initializer.extend(weights)
    del g.node[:]
    g.node.extend(kept)
    m.opset_import.append(helper.make_opsetid("edge_asr.b6a", 1))
    onnx.checker.check_model(m)

    tag = "-".join(parts) + suffix
    enc_out = directory / f"encoder-{tag}.onnx"
    onnx.save(m, enc_out)
    text = Path("configs/zipformer/b0.toml").read_text()
    (directory / f"{tag}.toml").write_text(
        text.replace(enc_src.name, os.path.relpath(enc_out, source))
    )
    print(
        f"Connected {tag}: {orig_nodes} -> {len(kept)} nodes (removed {orig_nodes - len(kept)} CPU nodes, 0 leaked!)"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    ap.add_argument("parts", choices=list(PARTS), nargs="+")
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    connect(args.directory, args.parts, args.suffix)
