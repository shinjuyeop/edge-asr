"""Single-Context 후보 연속 서브블록 FP32 ONNX 재구성 및 B0 대조 추출:
1) h4_a3n_ffn1: 전체 Subsampling A3n + Stack 1 Layer 0 feed_forward1 (+ residual)
2) s3_l0_tail2: Stack 3 Layer 0 conv_module2 + feed_forward3 + BiasNorm + bypass (2.89M, ~20 layers)
3) s4_l0_tail2: Stack 4 Layer 0 conv_module2 + feed_forward3 + BiasNorm + bypass (6.49M, ~20 layers)
"""

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper as h

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reconstruct import STACKS, FP32Graph, _val


def add_conv_block(
    g: FP32Graph,
    spec,
    pfx: str,
    tag: str,
    x_cur: str,
    cache_in: str,
    cache_out: str,
    weights: dict,
    sub: str,
) -> str:
    D, T_len = spec.D, spec.T
    cm_w = weights[pfx + f"{sub}.in_proj.weight"]
    cm_b = weights[pfx + f"{sub}.in_proj.bias"]
    a = g.linear_1x1(x_cur, cm_w[:D], cm_b[:D], f"{tag}_{sub}_ina")
    b = g.op(
        "Sigmoid",
        f"{tag}_{sub}_sig",
        g.linear_1x1(x_cur, cm_w[D : 2 * D], cm_b[D : 2 * D], f"{tag}_{sub}_inb"),
    )
    gated = g.op("Mul", f"{tag}_{sub}_glu", a, b)
    cat = g.op("Concat", f"{tag}_{sub}_cat", cache_in, gated, axis=2)
    g.slice1d(cat, 2, T_len, spec.causal_k - 1 + T_len, name=cache_out)

    cw = weights[pfx + f"{sub}.depthwise_conv.causal_conv.weight"][:, :, :, None]
    cb = weights[pfx + f"{sub}.depthwise_conv.causal_conv.bias"]
    causal = g.op(
        "Conv",
        f"{tag}_{sub}_causal",
        cat,
        g.const_f(g._uid(f"{tag}_{sub}_cw"), cw),
        g.const_f(g._uid(f"{tag}_{sub}_cb"), cb),
        group=D,
        kernel_shape=[spec.causal_k, 1],
        pads=[0, 0, 0, 0],
    )
    kw_full = weights[pfx + f"{sub}.depthwise_conv.chunkwise_conv.weight"]
    kb = weights[pfx + f"{sub}.depthwise_conv.chunkwise_conv.bias"]
    k_half_full = spec.conv_k // 2
    k_half = min(k_half_full, T_len - 1) if T_len > 1 else 0
    kw_crop = kw_full[:, :, k_half_full - k_half : k_half_full + k_half + 1, None]
    chunk = g.op(
        "Conv",
        f"{tag}_{sub}_chunk",
        gated,
        g.const_f(g._uid(f"{tag}_{sub}_kw"), kw_crop),
        g.const_f(g._uid(f"{tag}_{sub}_kb"), kb),
        group=D,
        kernel_shape=[2 * k_half + 1, 1],
        pads=[k_half, 0, k_half, 0],
    )
    cscale = weights[pfx + f"{sub}.depthwise_conv.chunkwise_conv_scale"]
    eff_scale = (cscale[0, :, :T_len] + cscale[1, :, -T_len:] + 1.0)[None, :, :, None]
    chunk_scaled = g.op(
        "Mul", f"{tag}_{sub}_csc", chunk, g.const_f(g._uid(f"{tag}_{sub}_sc"), eff_scale)
    )
    conv_sum = g.op("Add", f"{tag}_{sub}_sum", causal, chunk_scaled)
    act = g.swoosh(conv_sum, D, 1.0, 0.3132617, f"{tag}_{sub}_swr")
    out = g.linear_1x1(
        act,
        weights[pfx + f"{sub}.out_proj.weight"],
        weights[pfx + f"{sub}.out_proj.bias"],
        f"{tag}_{sub}_out",
    )
    return g.op("Add", f"{tag}_res_{sub}", x_cur, out)


def build_tail2(stack_idx: int, weights: dict, out_path: Path):
    spec = STACKS[stack_idx]
    gidx = spec.layer_offset
    D, T_len, ck = spec.D, spec.T, spec.causal_k
    pfx = f"encoder.encoders.{stack_idx}." + ("encoder." if stack_idx > 0 else "") + "layers.0."
    tag = f"L{gidx}"

    g = FP32Graph()
    x = add_conv_block(
        g,
        spec,
        pfx,
        tag,
        "x_in",
        f"cached_conv2_{gidx}",
        f"new_cached_conv2_{gidx}",
        weights,
        "conv_module2",
    )
    x = g.op("Add", f"{tag}_res_ff3", x, g.ffn(x, weights, pfx + "feed_forward3.", f"{tag}_ff3"))
    x = g.bias_norm(x, weights[pfx + "norm.bias"], weights[pfx + "norm.log_scale"], f"{tag}_norm")
    # Final bypass
    diff = g.op("Sub", f"{tag}_byp_diff", x, "x_orig")
    sc = g.const_f(
        g._uid(f"{tag}_byp_sc"), weights[pfx + "bypass.bypass_scale"].reshape(1, -1, 1, 1)
    )
    scaled = g.op("Mul", f"{tag}_byp_mul", diff, sc)
    g.op_named("Add", "x_out", "x_orig", scaled)

    inputs = [
        _val("x_orig", [1, D, T_len, 1]),
        _val("x_in", [1, D, T_len, 1]),
        _val(f"cached_conv2_{gidx}", [1, D, ck - 1, 1]),
    ]
    outputs = [
        _val("x_out", [1, D, T_len, 1]),
        _val(f"new_cached_conv2_{gidx}", [1, D, ck - 1, 1]),
    ]
    graph = h.make_graph(g.nodes, out_path.stem, inputs, outputs, initializer=g.inits)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 13)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))
    n_params = sum(int(np.prod(t.dims)) for t in g.inits)
    print(f"Built {out_path.name}: {len(g.nodes)} nodes, {n_params / 1e6:.2f}M params")


def build_h4_a3n_ffn1(weights: dict, out_path: Path):
    a3n_path = Path("models/zipformer-b3-20261130-01/a3n.onnx")
    a3n = onnx.load(str(a3n_path))
    g = FP32Graph()
    g.nodes.extend(a3n.graph.node)
    g.inits.extend(a3n.graph.initializer)

    # A3n output is `output` with shape [1, 192, 16, 1] (verify!)
    out_vi = {o.name: [d.dim_value for d in o.type.tensor_type.shape.dim] for o in a3n.graph.output}
    print("A3n outputs:", out_vi)
    # a3n output is [16, 1, 192] or [1, 192, 16, 1]? Check and transpose if needed!
    a3n_out_shape = out_vi["normalized"]
    assert a3n_out_shape == [1, 192, 16, 1]
    x_nchw = "normalized"

    pfx = "encoder.encoders.0.layers.0."
    ff1 = g.ffn(x_nchw, weights, pfx + "feed_forward1.", "L0_ff1")
    g.op_named("Add", "x_ff1_out", x_nchw, ff1)

    inputs = list(a3n.graph.input)
    outputs = list(a3n.graph.output) + [_val("x_ff1_out", [1, 192, 16, 1])]
    graph = h.make_graph(g.nodes, out_path.stem, inputs, outputs, initializer=g.inits)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 13)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))
    print(f"Built {out_path.name}: {len(g.nodes)} nodes")


def main():
    b6 = Path("models/zipformer-b6a-20261130-01")
    weights = dict(np.load(b6 / "encoder-fp32-weights.npz"))
    build_tail2(2, weights, b6 / "s3_l0_tail2.onnx")
    build_tail2(3, weights, b6 / "s4_l0_tail2.onnx")
    build_h4_a3n_ffn1(weights, b6 / "h4_a3n_ffn1.onnx")


if __name__ == "__main__":
    main()
