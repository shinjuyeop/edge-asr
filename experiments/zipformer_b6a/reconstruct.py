"""Zipformer2 Encoder의 임의 연속 층/스택을 고정 batch 1 FP32 ONNX 그래프로 재구성한다.

원본 epoch-99.pt FP32 가중치와 RelPositionalEncoding 테이블을 사용하며,
동적 Range/GatherElements/Tile 없이 고정 shape + 동적 additive attention mask로 표현한다.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh


@dataclass(frozen=True)
class StackSpec:
    stack_idx: int  # 0..5
    layer_offset: int  # global layer index of layer 0 in this stack
    num_layers: int
    T: int  # chunk frames in this stack
    L: int  # left context frames in this stack
    D: int  # encoder dim
    H: int  # num heads
    q_dim: int
    v_dim: int
    p_dim: int
    conv_k: int  # chunkwise kernel size (31 or 15)
    causal_k: int  # causal kernel size (16 or 8)
    mask_step: int  # stride in 128-frame mask (1,2,4,8,4,2)


STACKS = [
    StackSpec(0, 0, 2, 16, 128, 192, 4, 32, 12, 4, 31, 16, 1),
    StackSpec(1, 2, 2, 8, 64, 256, 4, 32, 12, 4, 31, 16, 2),
    StackSpec(2, 4, 4, 4, 32, 512, 8, 32, 12, 4, 15, 8, 4),
    StackSpec(3, 8, 5, 2, 16, 768, 8, 32, 12, 4, 15, 8, 8),
    StackSpec(4, 13, 4, 4, 32, 512, 8, 32, 12, 4, 15, 8, 4),
    StackSpec(5, 17, 2, 8, 64, 256, 4, 32, 12, 4, 31, 16, 2),
]


def _val(name: str, shape: list[int], dtype=T.FLOAT):
    return h.make_tensor_value_info(name, dtype, shape)


class FP32Graph:
    def __init__(self):
        self.nodes: list[onnx.NodeProto] = []
        self.inits: list[onnx.TensorProto] = []
        self._id = 0

    def _uid(self, prefix: str) -> str:
        self._id += 1
        return f"{prefix}_{self._id}"

    def const_f(self, name: str, data) -> str:
        arr = np.asarray(data, dtype=np.float32)
        self.inits.append(nh.from_array(arr, name))
        return name

    def const_i64(self, name: str, data) -> str:
        arr = np.asarray(data, dtype=np.int64)
        self.inits.append(nh.from_array(arr, name))
        return name

    def op(self, kind: str, prefix: str, *inputs: str, **attrs) -> str:
        out = self._uid(prefix)
        self.nodes.append(h.make_node(kind, list(inputs), [out], name=out, **attrs))
        return out

    def op_named(self, kind: str, out: str, *inputs: str, **attrs) -> str:
        self.nodes.append(h.make_node(kind, list(inputs), [out], name=self._uid(out), **attrs))
        return out

    def slice1d(self, x: str, axis: int, start: int, end: int, name: str | None = None) -> str:
        tag = self._uid("sl")
        s = self.const_i64(tag + "_s", [start])
        e = self.const_i64(tag + "_e", [end])
        a = self.const_i64(tag + "_a", [axis])
        st = self.const_i64(tag + "_st", [1])
        if name is not None:
            return self.op_named("Slice", name, x, s, e, a, st)
        return self.op("Slice", "slice", x, s, e, a, st)

    def reshape(self, x: str, shape: list[int], prefix: str = "reshape") -> str:
        sh = self.const_i64(self._uid("sh"), shape)
        return self.op("Reshape", prefix, x, sh)

    def linear_1x1(
        self, x: str, weight: np.ndarray, bias: np.ndarray | None, prefix: str, group: int = 1
    ) -> str:
        # weight: [out_c, in_c_per_group] -> [out_c, in_c_per_group, 1, 1]
        w_name = self.const_f(self._uid(prefix + "_w"), weight[:, :, None, None])
        ins = [x, w_name]
        if bias is not None:
            ins.append(self.const_f(self._uid(prefix + "_b"), bias))
        attrs = {"kernel_shape": [1, 1]}
        if group != 1:
            attrs["group"] = group
        return self.op("Conv", prefix, *ins, **attrs)

    def swoosh(self, x: str, channels: int, shift: float, offset: float, prefix: str) -> str:
        # B3에서 DFC 3.34.0 호환이 검증된 채널별 1x1 affine + Softplus 표현
        def affine(tag: str, scale: float, bias: float) -> str:
            w = self.const_f(self._uid(tag + "_w"), np.full((channels, 1, 1, 1), scale, np.float32))
            b = self.const_f(self._uid(tag + "_b"), np.full((channels,), bias, np.float32))
            return self.op("Conv", tag, x, w, b, group=channels, kernel_shape=[1, 1])

        soft = self.op("Softplus", prefix + "_soft", affine(prefix + "_shift", 1.0, -shift))
        lin = affine(prefix + "_lin", -0.08, -offset)
        return self.op("Add", prefix, soft, lin)

    def ffn(self, x: str, weights: dict[str, np.ndarray], pfx: str, tag: str) -> str:
        w_in = weights[pfx + "in_proj.weight"]
        b_in = weights[pfx + "in_proj.bias"]
        w_out = weights[pfx + "out_proj.weight"]
        b_out = weights[pfx + "out_proj.bias"]
        h1 = self.linear_1x1(x, w_in, b_in, tag + "_in")
        h2 = self.swoosh(h1, len(b_in), 4.0, 0.035, tag + "_sw")
        return self.linear_1x1(h2, w_out, b_out, tag + "_out")

    def bias_norm(self, x: str, bias: np.ndarray, log_scale: np.ndarray, tag: str) -> str:
        D = bias.size
        b = self.const_f(self._uid(tag + "_b"), bias.reshape(1, D, 1, 1))
        delta = self.op("Sub", tag + "_sub", x, b)
        sq = self.op("Mul", tag + "_sq", delta, delta)
        # DFC format propagation에서 MatMul 뒤 ReduceMean(axis=1) KeyError: groups를 피하기 위해
        # 수학적으로 완전히 동등한 1x1 Conv(weight=1/D)로 채널 평균을 계산한다.
        w_mean = self.const_f(self._uid(tag + "_mw"), np.full((1, D, 1, 1), 1.0 / D, np.float32))
        mean = self.op("Conv", tag + "_mean", sq, w_mean, kernel_shape=[1, 1])
        rms = self.op("Sqrt", tag + "_rms", mean)
        scale = self.const_f(self._uid(tag + "_sc"), np.exp(log_scale).reshape(1, 1, 1, 1))
        inv = self.op("Div", tag + "_inv", scale, rms)
        return self.op("Mul", tag, x, inv)

    def bypass(self, x_orig: str, x_cur: str, scale: np.ndarray, tag: str) -> str:
        diff = self.op("Sub", tag + "_diff", x_cur, x_orig)
        sc = self.const_f(self._uid(tag + "_sc"), scale.reshape(1, -1, 1, 1))
        scaled = self.op("Mul", tag + "_mul", diff, sc)
        return self.op("Add", tag, x_orig, scaled)


def add_encoder_layer(
    g: FP32Graph,
    spec: StackSpec,
    local_idx: int,
    x_in: str,
    attn_mask: str,
    cache_in: dict[str, str],
    weights: dict[str, np.ndarray],
    pe: np.ndarray,
    out_names: dict[str, str],
) -> str:
    """단일 Zipformer2 Encoder Layer를 FP32Graph에 추가한다.

    입력/출력 특징 레이아웃: [1, D, T, 1] (NCHW)
    캐시 레이아웃 (NCHW):
      key:         [1, H*q_dim, L, 1]
      nonlin_attn: [1, 3*D//4, L, 1]
      val1, val2:  [1, H*v_dim, L, 1]
      conv1, conv2:[1, D, causal_k-1, 1]
    attn_mask:     [1, 1, 1, L+T] (valid=0.0, masked=-1000.0)
    """
    s = spec.stack_idx
    gidx = spec.layer_offset + local_idx
    T_len, L_len, D, H = spec.T, spec.L, spec.D, spec.H
    q_dim, v_dim, p_dim = spec.q_dim, spec.v_dim, spec.p_dim
    nl_dim = (3 * D) // 4
    LT = L_len + T_len
    pfx = f"encoder.encoders.{s}." + ("encoder." if s > 0 else "") + f"layers.{local_idx}."
    tag = f"L{gidx}"

    # 1. Self-attention weights (Q, K, Q_pos + RelPos + Mask + Softmax)
    saw_w = weights[pfx + "self_attn_weights.in_proj.weight"]
    saw_b = weights[pfx + "self_attn_weights.in_proj.bias"]
    hq = H * q_dim
    hp = H * p_dim
    q_flat = g.linear_1x1(x_in, saw_w[:hq], saw_b[:hq], f"{tag}_q_proj")
    k_cur = g.linear_1x1(x_in, saw_w[hq : 2 * hq], saw_b[hq : 2 * hq], f"{tag}_k_proj")
    qp_flat = g.linear_1x1(
        x_in, saw_w[2 * hq : 2 * hq + hp], saw_b[2 * hq : 2 * hq + hp], f"{tag}_qp_proj"
    )

    # K cache update: [1, H*q_dim, LT, 1]
    k_all = g.op("Concat", f"{tag}_kcat", cache_in["key"], k_cur, axis=2)
    g.slice1d(k_all, 2, T_len, LT, name=out_names["key"])

    # Content score: Q [1, H, T, q_dim] @ K [1, H, q_dim, LT] -> [1, H, T, LT]
    q_4d = g.op(
        "Transpose", f"{tag}_qtr", g.reshape(q_flat, [1, H, q_dim, T_len]), perm=[0, 1, 3, 2]
    )
    k_4d = g.reshape(k_all, [1, H, q_dim, LT])
    content_score = g.op("MatMul", f"{tag}_qk", q_4d, k_4d)

    # Positional score: P = pe[999-(T+L)+1 : 999+T] @ linear_pos.weight.T
    # Slice qp_flat on time axis 2 per frame t, apply grouped 1x1 Conv with exact shifted P_t [H*LT, p_dim],
    # Concat on axis 2 -> [1, H*LT, T, 1] -> Reshape([1, H, LT, T]) -> Transpose([0,1,3,2]) -> [1, H, T, LT]!
    # Matches Hailo NHWC [-1, 1, T, H*LT] for ALL H heads without any grouped feature slicing!
    pe_len = 2 * T_len + L_len - 1
    pe_slice = pe[999 - (T_len + L_len) + 1 : 999 + T_len]
    assert pe_slice.shape == (pe_len, 48)
    p_mat = pe_slice @ weights[pfx + "self_attn_weights.linear_pos.weight"].T  # [pe_len, H*p_dim]
    p_by_h = np.transpose(p_mat.reshape(pe_len, H, p_dim), (1, 0, 2))  # [H, pe_len, p_dim]
    pos_frames = []
    for t in range(T_len):
        qp_t = g.slice1d(qp_flat, 2, t, t + 1)  # [1, H*p_dim, 1, 1]
        p_wt = p_by_h[:, T_len - 1 - t : T_len - 1 - t + LT, :].reshape(H * LT, p_dim)
        pos_frames.append(
            g.linear_1x1(qp_t, p_wt, None, f"{tag}_pos_t{t}", group=H)
        )  # [1, H*LT, 1, 1]
    pos_nchw = (
        g.op("Concat", f"{tag}_pos_cat", *pos_frames, axis=2)
        if len(pos_frames) > 1
        else pos_frames[0]
    )  # [1, H*LT, T, 1]
    pos_score = g.op(
        "Transpose",
        f"{tag}_postr",
        g.reshape(pos_nchw, [1, H, LT, T_len], f"{tag}_posr"),
        perm=[0, 1, 3, 2],
    )  # [1, H, T, LT]

    attn_logits = g.op("Add", f"{tag}_alogits", content_score, pos_score)
    # Use the exact same Reshape([1, H, LT, T]) -> Transpose([0, 1, 3, 2]) pattern as pos_4d!
    attn_mask_4d = g.op(
        "Transpose",
        f"{tag}_amask_tr",
        g.reshape(attn_mask, [1, H, LT, T_len], f"{tag}_amask_r"),
        perm=[0, 1, 3, 2],
    )
    attn_masked = g.op("Add", f"{tag}_amask", attn_logits, attn_mask_4d)
    attn_weights = g.op("Softmax", f"{tag}_softmax", attn_masked, axis=3)  # [1, H, T, LT]
    # Transpose once: [1, H, LT, T] so V^T @ A^T avoids Reshape+Transpose on V caches!
    attn_T = g.op("Transpose", f"{tag}_attnT", attn_weights, perm=[0, 1, 3, 2])  # [1, H, LT, T]

    # 2. feed_forward1 + residual
    x = g.op(
        "Add", f"{tag}_res_ff1", x_in, g.ffn(x_in, weights, pfx + "feed_forward1.", f"{tag}_ff1")
    )

    # 3. nonlin_attention + residual
    nl_w = weights[pfx + "nonlin_attention.in_proj.weight"]
    nl_b = weights[pfx + "nonlin_attention.in_proj.bias"]
    nl_s = g.op(
        "Tanh", f"{tag}_nl_tanh", g.linear_1x1(x, nl_w[:nl_dim], nl_b[:nl_dim], f"{tag}_nl_s")
    )
    nl_v_raw = g.linear_1x1(x, nl_w[nl_dim : 2 * nl_dim], nl_b[nl_dim : 2 * nl_dim], f"{tag}_nl_v")
    nl_v = g.op("Mul", f"{tag}_nl_vs", nl_v_raw, nl_s)
    nl_y = g.linear_1x1(
        x, nl_w[2 * nl_dim : 3 * nl_dim], nl_b[2 * nl_dim : 3 * nl_dim], f"{tag}_nl_y"
    )
    nl_all = g.op(
        "Concat", f"{tag}_nl_cat", cache_in["nonlin_attn"], nl_v, axis=2
    )  # [1, nl_dim, LT, 1]
    g.slice1d(nl_all, 2, T_len, LT, name=out_names["nonlin_attn"])

    # Select head 0 of attn_T [1, H, LT, T] via exact 1x1 Conv selector [1, H, 1, 1] = [1, 0, ..., 0]
    h0_sel = np.zeros((1, H, 1, 1), dtype=np.float32)
    h0_sel[0, 0, 0, 0] = 1.0
    attn_h0_T = g.op(
        "Conv",
        f"{tag}_ah0_sel",
        attn_T,
        g.const_f(g._uid(f"{tag}_h0w"), h0_sel),
        kernel_shape=[1, 1],
    )  # [1, 1, LT, T]
    nl_all_4d = g.reshape(nl_all, [1, 1, nl_dim, LT], f"{tag}_nl_r")  # [1, 1, nl_dim, LT]
    nl_ctx_T = g.op("MatMul", f"{tag}_nl_mm", nl_all_4d, attn_h0_T)  # [1, 1, nl_dim, T]
    nl_ctx_nchw = g.reshape(nl_ctx_T, [1, nl_dim, T_len, 1], f"{tag}_nl_out_r")  # [1, nl_dim, T, 1]
    nl_gated = g.op("Mul", f"{tag}_nl_gate", nl_ctx_nchw, nl_y)
    nl_out = g.linear_1x1(
        nl_gated,
        weights[pfx + "nonlin_attention.out_proj.weight"],
        weights[pfx + "nonlin_attention.out_proj.bias"],
        f"{tag}_nl_out",
    )
    x = g.op("Add", f"{tag}_res_nl", x, nl_out)

    # 4. self_attn1/2 + residual via exact (A V)^T = V^T A^T (matches k_4d reshape pattern cleanly!)
    def self_attn_block(x_cur: str, sub: str, cache_key: str) -> str:
        vw = weights[pfx + f"{sub}.in_proj.weight"]
        vb = weights[pfx + f"{sub}.in_proj.bias"]
        v_cur = g.linear_1x1(x_cur, vw, vb, f"{tag}_{sub}_in")  # [1, H*v_dim, T, 1]
        v_all = g.op(
            "Concat", f"{tag}_{sub}_cat", cache_in[cache_key], v_cur, axis=2
        )  # [1, H*v_dim, LT, 1]
        g.slice1d(v_all, 2, T_len, LT, name=out_names[cache_key])
        v_4d = g.reshape(v_all, [1, H, v_dim, LT], f"{tag}_{sub}_vr")  # [1, H, v_dim, LT]
        av_T = g.op("MatMul", f"{tag}_{sub}_mm", v_4d, attn_T)  # [1, H, v_dim, T]
        av_nchw = g.reshape(av_T, [1, H * v_dim, T_len, 1], f"{tag}_{sub}_ar")  # [1, H*v_dim, T, 1]
        out = g.linear_1x1(
            av_nchw,
            weights[pfx + f"{sub}.out_proj.weight"],
            weights[pfx + f"{sub}.out_proj.bias"],
            f"{tag}_{sub}_out",
        )
        return g.op("Add", f"{tag}_res_{sub}", x_cur, out)

    x = self_attn_block(x, "self_attn1", "val1")

    # 5. conv_module1 + residual
    def conv_block(x_cur: str, sub: str, cache_key: str) -> str:
        cm_w = weights[pfx + f"{sub}.in_proj.weight"]
        cm_b = weights[pfx + f"{sub}.in_proj.bias"]
        a = g.linear_1x1(x_cur, cm_w[:D], cm_b[:D], f"{tag}_{sub}_ina")
        b = g.op(
            "Sigmoid",
            f"{tag}_{sub}_sig",
            g.linear_1x1(x_cur, cm_w[D : 2 * D], cm_b[D : 2 * D], f"{tag}_{sub}_inb"),
        )
        gated = g.op("Mul", f"{tag}_{sub}_glu", a, b)  # [1, D, T, 1]
        cat = g.op(
            "Concat", f"{tag}_{sub}_cat", cache_in[cache_key], gated, axis=2
        )  # [1, D, causal_k-1+T, 1]
        g.slice1d(cat, 2, T_len, spec.causal_k - 1 + T_len, name=out_names[cache_key])

        cw = weights[pfx + f"{sub}.depthwise_conv.causal_conv.weight"][
            :, :, :, None
        ]  # [D, 1, causal_k, 1]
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

        # Chunkwise conv: crop unused outer taps when T < conv_k for exactness & efficiency
        kw_full = weights[pfx + f"{sub}.depthwise_conv.chunkwise_conv.weight"]  # [D, 1, conv_k]
        kb = weights[pfx + f"{sub}.depthwise_conv.chunkwise_conv.bias"]
        k_half_full = spec.conv_k // 2
        k_half = min(k_half_full, T_len - 1) if T_len > 1 else 0
        kw_crop = kw_full[
            :, :, k_half_full - k_half : k_half_full + k_half + 1, None
        ]  # [D, 1, 2*k_half+1, 1]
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
        cscale = weights[pfx + f"{sub}.depthwise_conv.chunkwise_conv_scale"]  # [2, D, conv_k]
        eff_scale = (cscale[0, :, :T_len] + cscale[1, :, -T_len:] + 1.0)[
            None, :, :, None
        ]  # [1, D, T, 1]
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

    x = conv_block(x, "conv_module1", "conv1")

    # 6. feed_forward2 + residual
    x = g.op("Add", f"{tag}_res_ff2", x, g.ffn(x, weights, pfx + "feed_forward2.", f"{tag}_ff2"))

    # 7. bypass_mid
    x = g.bypass(x_in, x, weights[pfx + "bypass_mid.bypass_scale"], f"{tag}_bypass_mid")

    # 8. self_attn2 + residual
    x = self_attn_block(x, "self_attn2", "val2")

    # 9. conv_module2 + residual
    x = conv_block(x, "conv_module2", "conv2")

    # 10. feed_forward3 + residual
    x = g.op("Add", f"{tag}_res_ff3", x, g.ffn(x, weights, pfx + "feed_forward3.", f"{tag}_ff3"))

    # 11. BiasNorm
    x = g.bias_norm(x, weights[pfx + "norm.bias"], weights[pfx + "norm.log_scale"], f"{tag}_norm")

    # 12. bypass
    out_final = out_names["x"]
    diff = g.op("Sub", f"{tag}_byp_diff", x, x_in)
    sc = g.const_f(
        g._uid(f"{tag}_byp_sc"), weights[pfx + "bypass.bypass_scale"].reshape(1, -1, 1, 1)
    )
    scaled = g.op("Mul", f"{tag}_byp_mul", diff, sc)
    return g.op_named("Add", out_final, x_in, scaled)


def build_stack_layers_onnx(
    stack_idx: int,
    layer_indices: list[int],
    weights_path: Path,
    pe_path: Path,
    output_path: Path,
):
    spec = STACKS[stack_idx]
    weights = dict(np.load(weights_path))
    pe = np.load(pe_path)
    g = FP32Graph()

    T_len, L_len, D, H = spec.T, spec.L, spec.D, spec.H
    hq = H * spec.q_dim
    hv = H * spec.v_dim
    nl_dim = (3 * D) // 4
    ck = spec.causal_k - 1

    inputs = [
        _val("x_in", [1, D, T_len, 1]),
        _val("attn_mask", [1, H * (L_len + T_len), T_len, 1]),
    ]
    outputs = [_val("x_out", [1, D, T_len, 1])]

    cur_x = "x_in"
    for pos, local_idx in enumerate(layer_indices):
        gidx = spec.layer_offset + local_idx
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
        out_x = "x_out" if pos == len(layer_indices) - 1 else f"x_after_L{gidx}"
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
        f"Built {output_path}: stack={stack_idx + 1} layers={layer_indices} nodes={len(g.nodes)} inputs={len(inputs)} outputs={len(outputs)}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", type=int, required=True, help="0-based stack index (0..5)")
    ap.add_argument("--layers", type=int, nargs="+", required=True, help="local layer indices")
    ap.add_argument(
        "--weights",
        type=Path,
        default=Path("models/zipformer-b6a-20261130-01/encoder-fp32-weights.npz"),
    )
    ap.add_argument(
        "--pe", type=Path, default=Path("models/zipformer-b6a-20261130-01/rel-pos-emb.npy")
    )
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    build_stack_layers_onnx(args.stack, args.layers, args.weights, args.pe, args.output)
