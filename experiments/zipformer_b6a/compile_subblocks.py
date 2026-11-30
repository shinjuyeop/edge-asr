"""Single-Context 후보(h4_a3n_ffn1, s3_l0_tail2, s4_l0_tail2, s4_l0_tail2_c4) DFC 3.34.0 컴파일."""

import hashlib
import os
from pathlib import Path

import numpy as np
import onnx


def collect_subblock_calib():
    """B0 배포 ONNX에서 s3_l0/s4_l0의 self_attn2 뒤 텐서(tail2 입력)를 기존 173개 cal/98개 eval에서 추출."""
    b6 = Path("models/zipformer-b6a-20261130-01")
    out_npz = b6 / "calib/tail2-tensors.npz"
    if out_npz.exists():
        return dict(np.load(out_npz))
    import onnxruntime as ort

    enc = next(Path("models/asr-comparison-20261127-01/zipformer-174m-320ms").glob("encoder*.onnx"))
    # Extract s3_l0 and s4_l0 up to /Add_194_output_0 (s4) and s3 equivalent
    m = onnx.load(str(enc))
    g = m.graph
    # Find s3_l0 after self_attn2 Add
    s3_attn2_add = None
    for n in g.node:
        if n.op_type == "Add" and any(
            "encoders.2.encoder.layers.0.self_attn2.out_proj.bias" in i for i in n.input
        ):
            out_proj_t = n.output[0]
            for n2 in g.node:
                if n2.op_type == "Add" and out_proj_t in n2.input:
                    s3_attn2_add = n2.output[0]
                    break
    assert s3_attn2_add is not None, "s3 self_attn2 Add not found"
    s4_attn2_add = "/Add_194_output_0"
    print(f"Found tail2 entry tensors: s3={s3_attn2_add}, s4={s4_attn2_add}")

    # Run B0 s3_l0 & s4_l0 subgraphs with extra outputs
    res = {}
    for split, npz_name in [("cal", "cal-tensors.npz"), ("eval", "eval-tensors.npz")]:
        src = dict(np.load(b6 / "calib" / npz_name))
        N = len(src["x"])
        for tag, sub_name, in_key, mid_t, out_t in [
            ("s3", "s3_l0", "s3_in", s3_attn2_add, "/bypass_4/Add_output_0"),
            ("s4", "s4_l0", "s4_in", s4_attn2_add, "/bypass_8/Add_output_0"),
        ]:
            sm = onnx.load(str(b6 / "b0-subgraphs" / f"{sub_name}-b0.onnx"))
            sm.graph.output.append(
                onnx.helper.make_tensor_value_info(mid_t, onnx.TensorProto.FLOAT, None)
            )
            sess = ort.InferenceSession(sm.SerializeToString(), providers=["CPUExecutionProvider"])
            in_names = [i.name for i in sess.get_inputs()]
            mids, outs = [], []
            for i in range(N):
                f = {}
                for k in in_names:
                    if k == "/Slice_2_output_0":
                        f[k] = src["mask"][i]
                    elif k in (
                        "/downsample_1/ReduceSum_output_0",
                        "/downsample_2/ReduceSum_output_0",
                    ):
                        f[k] = src[in_key][i]
                    else:
                        f[k] = src[k][i]
                o = sess.run([out_t, mid_t], f)
                outs.append(o[0])
                mids.append(o[1])
            res[f"{split}_{tag}_mid"] = np.stack(mids, axis=0)
            res[f"{split}_{tag}_out"] = np.stack(outs, axis=0)
    np.savez(out_npz, **res)
    return res


def compile_one(
    name: str, onnx_name: str, named_inputs: dict[str, np.ndarray], comp_level: int = 0
):
    from hailo_sdk_client import ClientRunner

    root = Path.cwd().resolve()
    onnx_path = root / "models/zipformer-b6a-20261130-01" / f"{onnx_name}.onnx"
    hef_out = root / "models/zipformer-b6a-20261130-01" / f"{name}.hef"
    work = root / "results/optimization/zipformer-b6a-20261130-01/host" / f"build-{name}"
    work.mkdir(parents=True, exist_ok=True)
    orig_cwd = os.getcwd()
    os.chdir(work)
    try:
        runner = ClientRunner(hw_arch="hailo8l")
        runner.translate_onnx_model(str(onnx_path), name)
        runner.save_har("parsed.har")
        hn = runner.get_hn_dict()
        dataset = {}
        for lname, lspec in hn["layers"].items():
            if lspec["type"] == "input_layer":
                orig = lspec["original_names"][0]
                arr = named_inputs[orig]
                exp = tuple(lspec["output_shapes"][0][1:])
                assert arr.shape[1:] == exp, f"{lname}({orig}): {arr.shape[1:]} != {exp}"
                dataset[lname] = arr
        n_cal = len(next(iter(named_inputs.values())))
        script = (
            f"model_optimization_flavor(optimization_level=0, compression_level={comp_level})\n"
            f"model_optimization_config(calibration, calibset_size={n_cal})\n"
        )
        runner.load_model_script(script)
        runner.optimize(dataset)
        runner.save_har("quantized.har")
        binary = runner.compile()
        hef_out.write_bytes(binary)
        print(f"SUCCESS {name}: bytes={len(binary)} sha256={hashlib.sha256(binary).hexdigest()}")
    finally:
        os.chdir(orig_cwd)


def main():
    b6 = Path("models/zipformer-b6a-20261130-01")
    cal = dict(np.load(b6 / "calib/cal-tensors.npz"))
    t2 = collect_subblock_calib()

    # 1) h4_a3n_ffn1 (A3n + Stack 1 Layer 0 feed_forward1)
    h4_in = {
        "input": np.ascontiguousarray(cal["x"].reshape(-1, 45, 80, 1), dtype=np.float32),
        "cache": np.ascontiguousarray(
            cal["embed_states"][:, 0].transpose(0, 2, 3, 1), dtype=np.float32
        ),
    }
    compile_one("h4_a3n_ffn1", "h4_a3n_ffn1", h4_in, comp_level=0)

    # 2) s3_l0_tail2 (2.78M, ~20 layers -> Single Context target!)
    s3_in = {
        "x_orig": np.ascontiguousarray(cal["s3_in"], dtype=np.float32),
        "x_in": np.ascontiguousarray(t2["cal_s3_mid"], dtype=np.float32),
        "cached_conv2_4": np.ascontiguousarray(
            np.transpose(cal["cached_conv2_4"][:, 0], (0, 2, 1))[:, :, None, :], dtype=np.float32
        ),
    }
    compile_one("s3_l0_tail2", "s3_l0_tail2", s3_in, comp_level=0)

    # 3) s4_l0_tail2 (5.73M, 8-bit) and s4_l0_tail2_c4 (4-bit compression_level=2)
    s4_in = {
        "x_orig": np.ascontiguousarray(cal["s4_in"], dtype=np.float32),
        "x_in": np.ascontiguousarray(t2["cal_s4_mid"], dtype=np.float32),
        "cached_conv2_8": np.ascontiguousarray(
            np.transpose(cal["cached_conv2_8"][:, 0], (0, 2, 1))[:, :, None, :], dtype=np.float32
        ),
    }
    compile_one("s4_l0_tail2", "s4_l0_tail2", s4_in, comp_level=0)
    compile_one("s4_l0_tail2_c4", "s4_l0_tail2", s4_in, comp_level=2)


if __name__ == "__main__":
    main()
