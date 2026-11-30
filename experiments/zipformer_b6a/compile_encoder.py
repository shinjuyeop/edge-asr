"""재구성한 FP32 Encoder 파티션을 실제 스트리밍 Calibration으로 Hailo-8L HEF로 컴파일한다."""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
from hailo_sdk_client import ClientRunner
from reconstruct import STACKS


def build_calib_dataset(
    hn: dict, cal: dict, stack_idx: int, layer_indices: list[int], mask_val: float = -20.0
):
    spec = STACKS[stack_idx]
    T_len, L_len, H = spec.T, spec.L, spec.H
    LT = L_len + T_len
    in_key = {0: "s1_in", 1: "s2_in", 2: "s3_in", 3: "s4_in"}[stack_idx]
    x_raw = cal[in_key]  # [N, T, 1, D]
    # Convert to NHWC [N, T, 1, D] (matches ONNX [1, D, T, 1] -> Hailo NHWC [N, T, 1, D]!)
    x_nhwc = np.ascontiguousarray(x_raw, dtype=np.float32)

    # Mask: cal["mask"] is [N, 1, 128] bool
    m_raw = cal["mask"][:, 0, :]  # [N, 128]
    m_full = np.concatenate([m_raw, np.zeros((len(m_raw), 16), dtype=bool)], axis=1)  # [N, 144]
    m_sl = m_full[:, :: spec.mask_step]  # [N, LT]
    assert m_sl.shape[1] == LT
    # ONNX attn_mask is [1, H*LT, T, 1] -> Hailo NHWC is [N, T, 1, H*LT]!
    m_float = np.where(m_sl, mask_val, 0.0).astype(np.float32)  # [N, LT]
    m_h = np.tile(m_float, (1, H))  # [N, H*LT]
    m_nhwc = np.ascontiguousarray(
        np.repeat(m_h[:, None, None, :], T_len, axis=1), dtype=np.float32
    )  # [N, T, 1, H*LT]

    # Map original ONNX input names to NHWC arrays
    named = {"x_in": x_nhwc, "attn_mask": m_nhwc}
    for l_idx in layer_indices:
        gidx = spec.layer_offset + l_idx
        # key: cal [N, L, 1, H*q] -> NHWC [N, L, 1, H*q]
        named[f"cached_key_{gidx}"] = np.ascontiguousarray(
            cal[f"cached_key_{gidx}"], dtype=np.float32
        )
        # nonlin_attn: cal [N, 1, 1, L, nl_dim] -> NHWC [N, L, 1, nl_dim]
        named[f"cached_nonlin_attn_{gidx}"] = np.ascontiguousarray(
            cal[f"cached_nonlin_attn_{gidx}"][:, 0, 0, :, :][:, :, None, :], dtype=np.float32
        )
        # val1, val2: cal [N, L, 1, H*v] -> NHWC [N, L, 1, H*v]
        named[f"cached_val1_{gidx}"] = np.ascontiguousarray(
            cal[f"cached_val1_{gidx}"], dtype=np.float32
        )
        named[f"cached_val2_{gidx}"] = np.ascontiguousarray(
            cal[f"cached_val2_{gidx}"], dtype=np.float32
        )
        # conv1, conv2: cal [N, 1, D, ck] -> ONNX [1, D, ck, 1] -> NHWC [N, ck, 1, D]
        for ck_name in ("conv1", "conv2"):
            c = cal[f"cached_{ck_name}_{gidx}"][:, 0, :, :]  # [N, D, ck]
            named[f"cached_{ck_name}_{gidx}"] = np.ascontiguousarray(
                np.transpose(c, (0, 2, 1))[:, :, None, :], dtype=np.float32
            )

    # Match HN input_layer names using original_names!
    dataset = {}
    for lname, lspec in hn["layers"].items():
        if lspec["type"] == "input_layer":
            orig = lspec["original_names"][0]
            arr = named[orig]
            exp_shape = tuple(lspec["output_shapes"][0][1:])
            assert arr.shape[1:] == exp_shape, (
                f"Shape mismatch for {lname} ({orig}): got {arr.shape[1:]} expected {exp_shape}"
            )
            dataset[lname] = arr
    assert len(dataset) == len(named), f"Matched {len(dataset)} vs {len(named)}"
    return dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--stack", type=int, required=True)
    ap.add_argument("--layers", type=int, nargs="+", required=True)
    ap.add_argument("--opt-level", type=int, default=0)
    ap.add_argument("--comp-level", type=int, default=0)
    ap.add_argument("--mask-val", type=float, default=-20.0)
    args = ap.parse_args()

    root = Path.cwd().resolve()
    onnx_path = root / "models/zipformer-b6a-20261130-01" / f"{args.name}.onnx"
    cal_path = root / "models/zipformer-b6a-20261130-01/calib/cal-tensors.npz"
    hef_out = root / "models/zipformer-b6a-20261130-01" / f"{args.name}.hef"
    work = root / "results/optimization/zipformer-b6a-20261130-01/host" / f"build-{args.name}"
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)

    cal = dict(np.load(cal_path))
    runner = ClientRunner(hw_arch="hailo8l")
    runner.translate_onnx_model(str(onnx_path), args.name)
    runner.save_har("parsed.har")
    hn = runner.get_hn_dict()
    dataset = build_calib_dataset(hn, cal, args.stack, args.layers, mask_val=args.mask_val)
    n_cal = len(next(iter(dataset.values())))
    script = (
        f"model_optimization_flavor(optimization_level={args.opt_level}, compression_level={args.comp_level})\n"
        f"model_optimization_config(calibration, calibset_size={n_cal})\n"
    )
    runner.load_model_script(script)
    runner.optimize(dataset)
    runner.save_har("quantized.har")
    binary = runner.compile()
    hef_out.write_bytes(binary)
    print(f"SUCCESS {args.name}: bytes={len(binary)} sha256={hashlib.sha256(binary).hexdigest()}")


if __name__ == "__main__":
    main()
