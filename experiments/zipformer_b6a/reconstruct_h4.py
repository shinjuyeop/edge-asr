"""H4: 전체 Subsampling(A3n)과 Stack 1 전체(Layers 0, 1)를 단일 FP32 ONNX 그래프로 결합한다."""

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper as h

sys.path.insert(0, "experiments/zipformer_b6a")
from reconstruct import STACKS, FP32Graph, _val, add_encoder_layer


def build_h4(output_path: Path):
    b3_dir = Path("models/zipformer-b3-20261130-01")
    b6_dir = Path("models/zipformer-b6a-20261130-01")
    weights = dict(np.load(b6_dir / "encoder-fp32-weights.npz"))
    pe = np.load(b6_dir / "rel-pos-emb.npy")

    # Start from exact verified B3 a3n.onnx!
    a3n = onnx.load(b3_dir / "a3n.onnx")
    g = FP32Graph()
    g.nodes.extend(a3n.graph.node)
    g.inits.extend(a3n.graph.initializer)
    # a3n inputs: input [1, 1, 45, 80], cache [1, 128, 3, 19]
    # a3n outputs: normalized [1, 192, 16, 1], carry [1, 128, 3, 19]
    a3n_feat = a3n.graph.output[0].name
    a3n_carry = a3n.graph.output[1].name

    spec = STACKS[0]  # Stack 1: 2 layers, T=16, L=128, D=192, H=4
    T_len, L_len, D, H = spec.T, spec.L, spec.D, spec.H
    hq, hv, nl_dim, ck = H * spec.q_dim, H * spec.v_dim, (3 * D) // 4, spec.causal_k - 1

    inputs = [
        _val("input", [1, 1, 45, 80]),
        _val("cache", [1, 128, 3, 19]),
        _val("attn_mask", [1, H * (L_len + T_len), T_len, 1]),
    ]
    outputs = [
        _val("x_out", [1, D, T_len, 1]),
        _val(a3n_carry, [1, 128, 3, 19]),
    ]

    cur_x = a3n_feat
    for pos, local_idx in enumerate([0, 1]):
        gidx = local_idx
        c_in = {
            "key": f"cached_key_{gidx}",
            "nonlin_attn": f"cached_nonlin_attn_{gidx}",
            "val1": f"cached_val1_{gidx}",
            "val2": f"cached_val2_{gidx}",
            "conv1": f"cached_conv1_{gidx}",
            "conv2": f"cached_conv2_{gidx}",
        }
        inputs.extend(
            [
                _val(c_in["key"], [1, hq, L_len, 1]),
                _val(c_in["nonlin_attn"], [1, nl_dim, L_len, 1]),
                _val(c_in["val1"], [1, hv, L_len, 1]),
                _val(c_in["val2"], [1, hv, L_len, 1]),
                _val(c_in["conv1"], [1, D, ck, 1]),
                _val(c_in["conv2"], [1, D, ck, 1]),
            ]
        )
        out_x = "x_out" if pos == 1 else f"x_after_L{gidx}"
        c_out = {
            "x": out_x,
            "key": f"new_cached_key_{gidx}",
            "nonlin_attn": f"new_cached_nonlin_attn_{gidx}",
            "val1": f"new_cached_val1_{gidx}",
            "val2": f"new_cached_val2_{gidx}",
            "conv1": f"new_cached_conv1_{gidx}",
            "conv2": f"new_cached_conv2_{gidx}",
        }
        outputs.extend(
            [
                _val(c_out["key"], [1, hq, L_len, 1]),
                _val(c_out["nonlin_attn"], [1, nl_dim, L_len, 1]),
                _val(c_out["val1"], [1, hv, L_len, 1]),
                _val(c_out["val2"], [1, hv, L_len, 1]),
                _val(c_out["conv1"], [1, D, ck, 1]),
                _val(c_out["conv2"], [1, D, ck, 1]),
            ]
        )
        cur_x = add_encoder_layer(g, spec, local_idx, cur_x, "attn_mask", c_in, weights, pe, c_out)

    graph = h.make_graph(g.nodes, output_path.stem, inputs, outputs, g.inits)
    model = h.make_model(graph, ir_version=8, opset_imports=[h.make_opsetid("", 13)])
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, output_path)
    print(
        f"Built H4 {output_path}: nodes={len(g.nodes)} inputs={len(inputs)} outputs={len(outputs)}"
    )


if __name__ == "__main__":
    build_h4(Path("models/zipformer-b6a-20261130-01/h4_a3n_s1.onnx"))
