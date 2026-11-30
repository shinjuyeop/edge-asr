"""H4 (전체 Subsampling A3n + Stack 1 전체 2층) 단일 HEF 컴파일러."""

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
from hailo_sdk_client import ClientRunner

sys.path.insert(0, "experiments/zipformer_b6a")
from reconstruct import STACKS


def main():
    root = Path.cwd().resolve()
    name = "h4_a3n_s1"
    onnx_path = root / "models/zipformer-b6a-20261130-01" / f"{name}.onnx"
    cal = dict(np.load(root / "models/zipformer-b6a-20261130-01/calib/cal-tensors.npz"))
    hef_out = root / "models/zipformer-b6a-20261130-01" / f"{name}.hef"
    work = root / "results/optimization/zipformer-b6a-20261130-01/host" / f"build-{name}"
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)

    runner = ClientRunner(hw_arch="hailo8l")
    runner.translate_onnx_model(str(onnx_path), name)
    runner.save_har("parsed.har")
    hn = runner.get_hn_dict()

    spec = STACKS[0]
    T_len, H = spec.T, spec.H
    m_raw = cal["mask"][:, 0, :]
    m_full = np.concatenate([m_raw, np.zeros((len(m_raw), 16), dtype=bool)], axis=1)
    m_sl = m_full[:, :: spec.mask_step]
    m_float = np.where(m_sl, -20.0, 0.0).astype(np.float32)
    m_h = np.tile(m_float, (1, H))
    m_nhwc = np.ascontiguousarray(np.repeat(m_h[:, None, None, :], T_len, axis=1), dtype=np.float32)

    named = {
        "input": np.ascontiguousarray(cal["x"].reshape(-1, 45, 80, 1), dtype=np.float32),
        "cache": np.ascontiguousarray(
            cal["embed_states"][:, 0].transpose(0, 2, 3, 1), dtype=np.float32
        ),
        "attn_mask": m_nhwc,
    }
    for gidx in (0, 1):
        named[f"cached_key_{gidx}"] = np.ascontiguousarray(
            cal[f"cached_key_{gidx}"], dtype=np.float32
        )
        named[f"cached_nonlin_attn_{gidx}"] = np.ascontiguousarray(
            cal[f"cached_nonlin_attn_{gidx}"][:, 0, 0, :, :][:, :, None, :], dtype=np.float32
        )
        named[f"cached_val1_{gidx}"] = np.ascontiguousarray(
            cal[f"cached_val1_{gidx}"], dtype=np.float32
        )
        named[f"cached_val2_{gidx}"] = np.ascontiguousarray(
            cal[f"cached_val2_{gidx}"], dtype=np.float32
        )
        for ck_name in ("conv1", "conv2"):
            c = cal[f"cached_{ck_name}_{gidx}"][:, 0, :, :]
            named[f"cached_{ck_name}_{gidx}"] = np.ascontiguousarray(
                np.transpose(c, (0, 2, 1))[:, :, None, :], dtype=np.float32
            )

    dataset = {}
    for lname, lspec in hn["layers"].items():
        if lspec["type"] == "input_layer":
            orig = lspec["original_names"][0]
            arr = named[orig]
            exp_shape = tuple(lspec["output_shapes"][0][1:])
            assert arr.shape[1:] == exp_shape, f"{lname} ({orig}): {arr.shape[1:]} != {exp_shape}"
            dataset[lname] = arr
    assert len(dataset) == len(named)

    n_cal = len(named["input"])
    script = (
        "model_optimization_flavor(optimization_level=0, compression_level=0)\n"
        f"model_optimization_config(calibration, calibset_size={n_cal})\n"
    )
    runner.load_model_script(script)
    runner.optimize(dataset)
    runner.save_har("quantized.har")
    binary = runner.compile()
    hef_out.write_bytes(binary)
    print(f"SUCCESS {name}: bytes={len(binary)} sha256={hashlib.sha256(binary).hexdigest()}")


if __name__ == "__main__":
    main()
