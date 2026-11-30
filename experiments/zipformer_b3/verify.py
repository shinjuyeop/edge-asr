"""보정에 쓰지 않은 E0 활성값으로 고정 FP32 경계와 원본을 대조한다."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


def verify(directory):
    def load(key):
        return np.load(directory / f"eval-{key}.npy", mmap_mode="r")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1

    def session(name):
        return ort.InferenceSession(
            str(directory / (name + ".onnx")), opts, providers=["CPUExecutionProvider"]
        )

    weights = np.load(directory / "checkpoint-parts.npz")
    fp = session("a3")
    caches, features = load("cache"), load("x")
    records = {}
    for name in ["a1", "a2", "a3n", "a3p", "bs", "bc"]:
        candidate = session(name)
        xvals = load(name) if name.startswith("b") else features
        b0 = (
            load(name + "_out")
            if name.startswith("b")
            else load("bs")
            if name.startswith("a3")
            else None
        )
        full_stem = load("stem")
        max_error, cache_error, cpu_diff = [], [], []
        for i, x in enumerate(xvals):
            if name.startswith("b"):
                prefix = (
                    "encoder.encoders.0." if name == "bs" else "encoder.encoders.3.encoder."
                ) + "layers.0.feed_forward1."
                affine = x @ weights[prefix + "in_proj.weight"].T + weights[prefix + "in_proj.bias"]
                hidden = np.logaddexp(0, affine - 4) - 0.08 * affine - 0.035
                reference = (
                    hidden @ weights[prefix + "out_proj.weight"].T
                    + weights[prefix + "out_proj.bias"]
                )
                result = candidate.run(None, {"input": x.transpose(1, 2, 0)[:, :, :, None]})[0][
                    0, :, :, 0
                ].T[:, None, :]
            elif name.startswith("a3"):
                reference, ref_cache = fp.run(None, {"x": x, "embed_states": caches[i]})
                result, cache = candidate.run(None, {"input": x[:, None], "cache": caches[i]})
                cache_error.append(float(np.abs(cache - ref_cache).max()))
                result = result[0, :, :, 0].T[:, None, :]
                if name == "a3p":
                    delta = result - weights["encoder_embed.out_norm.bias"]
                    result = (
                        result
                        * np.exp(weights["encoder_embed.out_norm.log_scale"])
                        / np.sqrt(np.mean(delta**2, axis=-1, keepdims=True))
                    )
            else:
                if name == "a1":
                    windows = np.lib.stride_tricks.sliding_window_view(
                        np.pad(x[0], ((0, 0), (1, 1))), (3, 3)
                    )
                    conv = np.einsum(
                        "hwkl,ckl->chw", windows, weights["encoder_embed.conv.0.weight"][:, 0]
                    )
                    reference = (conv + weights["encoder_embed.conv.0.bias"][:, None, None])[None]
                else:
                    reference = full_stem[i]
                result = candidate.run(None, {candidate.get_inputs()[0].name: x[:, None]})[0]
            max_error.append(float(np.max(np.abs(reference - result))))
            if b0 is not None:
                cpu_diff.append(float(np.mean(np.abs(result - b0[i]))))
        max_abs = max(max_error)
        if max_abs > 0.0001 or max(cache_error, default=0) > 0.0001:
            raise ValueError(f"{name} FP32 경계 오차 {max_abs}")
        records[name] = {
            "samples": len(xvals),
            "max_abs": max_abs,
            "cache_max_abs": max(cache_error, default=None),
            "deployed_int8_mae": float(np.mean(cpu_diff)) if cpu_diff else None,
        }
    return records


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    args = cli.parse_args()
    print(json.dumps(verify(args.directory), indent=2))
