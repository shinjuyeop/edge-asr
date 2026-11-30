"""Stage 5: RP5 동일 98개 분리 평가 텐서에서 CPU B0 / CPU FP32 / Hailo-8L 왕복 및 CPU 시간을 계측한다."""

import argparse
import json
import resource
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

# Stack specs: (stack_idx, layer_indices, T, L, D, H, mask_step, in_key)
SPECS = {
    "s1_l0": (0, [0], 16, 128, 192, 4, 1, "s1_in"),
    "s1_full": (0, [0, 1], 16, 128, 192, 4, 1, "s1_in"),
    "s2_full": (1, [2, 3], 8, 64, 256, 4, 2, "s2_in"),
    "s3_l0": (2, [4], 4, 32, 512, 8, 4, "s3_in"),
    "s4_l0": (3, [8], 2, 16, 768, 8, 8, "s4_in"),
    "h4_a3n_s1": (0, [0, 1], 16, 128, 192, 4, 1, "x"),
}


def summary(values):
    a = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(a.mean()),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "max": float(a.max()),
    }


def build_mask_nhwc(mask_1_128, mask_step, H, T_len, mask_val=-20.0):
    full = np.concatenate([mask_1_128, np.zeros((1, 16), dtype=bool)], axis=1)
    sl = full[:, ::mask_step]  # [1, LT]
    mf = np.where(sl, mask_val, 0.0).astype(np.float32)  # [1, LT]
    mh = np.tile(mf, (1, H))  # [1, H*LT]
    return np.ascontiguousarray(np.repeat(mh[:, None, None, :], T_len, axis=1))  # [1, T, 1, H*LT]


def run_cpu(asset_dir: Path, name: str, mode: str, ev: dict):
    import onnxruntime as ort

    _, gidxs, T_len, L_len, D, H, mstep, in_key = SPECS[name]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    model_path = (
        (asset_dir / "b0-subgraphs" / f"{name}-b0.onnx")
        if mode == "cpu-b0"
        else (asset_dir / f"{name}.onnx")
    )
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
    init_s = time.perf_counter() - t0
    in_names = [i.name for i in sess.get_inputs()]
    out_names = [o.name for o in sess.get_outputs()]

    # Pre-prepare feeds for all N eval samples
    N = len(ev["x"])
    feeds = []
    for idx in range(N):
        f = {}
        if mode == "cpu-b0":
            for k in in_names:
                if k == "/Slice_2_output_0":
                    f[k] = ev["mask"][idx]
                elif k in (
                    "/Slice_3_output_0",
                    "/downsample/ReduceSum_output_0",
                    "/downsample_1/ReduceSum_output_0",
                    "/downsample_2/ReduceSum_output_0",
                ):
                    f[k] = ev[in_key][idx]
                else:
                    f[k] = ev[k][idx]
        else:
            for k in in_names:
                if k == "x_in":
                    f[k] = np.ascontiguousarray(
                        np.transpose(ev[in_key][idx], (1, 2, 0))[:, :, :, None]
                    )
                elif k == "input":
                    f[k] = np.ascontiguousarray(ev["x"][idx][:, None, :, :])
                elif k == "cache":
                    f[k] = ev["embed_states"][idx]
                elif k == "attn_mask":
                    mh = build_mask_nhwc(ev["mask"][idx], mstep, H, T_len)  # [1, T, 1, H*LT]
                    f[k] = np.ascontiguousarray(np.transpose(mh, (0, 3, 1, 2)))
                elif "conv" in k:
                    f[k] = np.ascontiguousarray(ev[k][idx][:, :, :, None])
                elif "nonlin" in k:
                    f[k] = np.ascontiguousarray(np.transpose(ev[k][idx], (0, 3, 2, 1)))
                else:
                    f[k] = np.ascontiguousarray(np.transpose(ev[k][idx], (1, 2, 0))[:, :, :, None])
        feeds.append(f)

    for i in range(8):
        sess.run(out_names, feeds[i % N])

    lat, cpu = [], []
    reps = 3 if N >= 50 else 5
    for idx in list(range(N)) * reps:
        t0 = time.perf_counter_ns()
        c0 = time.process_time_ns()
        sess.run(out_names, feeds[idx])
        cpu.append((time.process_time_ns() - c0) / 1e6)
        lat.append((time.perf_counter_ns() - t0) / 1e6)

    return {
        "candidate": name,
        "mode": mode,
        "ort_version": ort.__version__,
        "initialization_s": init_s,
        "samples": N,
        "calls": len(lat),
        "latency_ms": summary(lat),
        "cpu_ms": summary(cpu),
        "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def run_hailo(asset_dir: Path, name: str, ev: dict, save_out_dir: Path | None = None):
    from hailo_platform import (
        HEF,
        ConfigureParams,
        FormatType,
        HailoSchedulingAlgorithm,
        HailoStreamInterface,
        InferVStreams,
        InputVStreamParams,
        OutputVStreamParams,
        VDevice,
    )

    _, gidxs, T_len, L_len, D, H, mstep, in_key = SPECS[name]
    N = len(ev["x"])
    hef_path = asset_dir / f"{name}.hef"

    with ExitStack() as stack:
        t0 = time.perf_counter()
        params = VDevice.create_params()
        params.scheduling_algorithm = HailoSchedulingAlgorithm.NONE
        device = stack.enter_context(VDevice(params))
        hef = HEF(str(hef_path))
        group = device.configure(
            hef, ConfigureParams.create_from_hef(hef, HailoStreamInterface.PCIe)
        )[0]
        in_params = InputVStreamParams.make_from_network_group(group, format_type=FormatType.UINT8)
        out_params = OutputVStreamParams.make_from_network_group(
            group, format_type=FormatType.UINT8
        )
        pipe = stack.enter_context(InferVStreams(group, in_params, out_params))
        stack.enter_context(group.activate(group.create_params()))
        init_s = time.perf_counter() - t0

        ins = list(hef.get_input_vstream_infos())
        outs = list(hef.get_output_vstream_infos())

        # Map vstream info to logical tensor getter via input layer original name order / shape
        # We rely on a sidecar port-map json written at compile time!
        pmap = json.loads((asset_dir / f"{name}.ports.json").read_text())
        in_map = pmap["inputs"]  # vstream_name -> original ONNX input name
        out_map = pmap["outputs"]  # vstream_name -> original ONNX output name

        def get_raw_nhwc(orig_name, idx):
            if orig_name == "x_in":
                return ev[in_key][idx]  # [T, 1, D] -> [1, T, 1, D]
            if orig_name == "input":
                return ev["x"][idx].reshape(1, 45, 80, 1)
            if orig_name == "cache":
                return np.transpose(ev["embed_states"][idx], (0, 2, 3, 1))
            if orig_name == "attn_mask":
                return build_mask_nhwc(ev["mask"][idx], mstep, H, T_len)
            if "conv" in orig_name:
                return np.transpose(ev[orig_name][idx][:, :, :], (0, 2, 1))[:, :, None, :]
            if "nonlin" in orig_name:
                return ev[orig_name][idx][:, 0, :, :][:, :, None, :]
            return ev[orig_name][idx][None, :, :, :]

        in_specs = []
        total_in_bytes = 0
        for vi in ins:
            orig = in_map[vi.name]
            q = vi.quant_info
            sh = tuple(vi.shape)
            total_in_bytes += int(np.prod(sh))
            in_specs.append((vi.name, orig, sh, float(q.qp_scale), float(q.qp_zp)))

        out_specs = []
        total_out_bytes = 0
        for vo in outs:
            orig = out_map[vo.name]
            q = vo.quant_info
            sh = tuple(vo.shape)
            total_out_bytes += int(np.prod(sh))
            out_specs.append((vo.name, orig, sh, float(q.qp_scale), float(q.qp_zp)))

        def step_infer(idx):
            t_b = time.perf_counter_ns()
            feed = {}
            for vname, orig, sh, sc, zp in in_specs:
                arr = get_raw_nhwc(orig, idx).reshape(1, *sh)
                feed[vname] = np.ascontiguousarray(
                    np.clip(np.rint(arr / sc + zp), 0, 255), dtype=np.uint8
                )
            t_p = time.perf_counter_ns()
            res = pipe.infer(feed)
            t_r = time.perf_counter_ns()
            deq = {}
            for vname, orig, sh, sc, zp in out_specs:
                raw = res[vname]
                deq[orig] = (raw.astype(np.float32) - zp) * sc
            t_e = time.perf_counter_ns()
            return deq, (t_p - t_b, t_r - t_p, t_e - t_r, t_e - t_b)

        for i in range(8):
            step_infer(i % N)

        lat, cpu, stg = [], [], []
        saved_x = []
        for r in range(3):
            for idx in range(N):
                t0 = time.perf_counter_ns()
                c0 = time.process_time_ns()
                deq, parts = step_infer(idx)
                cpu.append((time.process_time_ns() - c0) / 1e6)
                lat.append((time.perf_counter_ns() - t0) / 1e6)
                stg.append([p / 1e6 for p in parts])
                if r == 0 and "x_out" in deq:
                    saved_x.append(deq["x_out"][0])
        if save_out_dir is not None and saved_x:
            np.save(save_out_dir / f"{name}-hailo-xout.npy", np.stack(saved_x))

        stg_arr = np.array(stg)
        return {
            "candidate": name,
            "mode": "hailo",
            "hef_bytes": hef_path.stat().st_size,
            "uint8_in_bytes": total_in_bytes,
            "uint8_out_bytes": total_out_bytes,
            "initialization_s": init_s,
            "samples": N,
            "calls": len(lat),
            "latency_ms": summary(lat),
            "cpu_ms": summary(cpu),
            "stages_ms": {
                k: summary(stg_arr[:, i])
                for i, k in enumerate(["pack_quant", "api", "dequant", "roundtrip"])
            },
            "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("asset_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("name", choices=list(SPECS))
    ap.add_argument("mode", choices=["cpu-b0", "cpu-fp", "hailo"])
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ev = dict(np.load(args.asset_dir / "calib/eval-tensors.npz"))
    if args.mode == "hailo":
        res = run_hailo(args.asset_dir, args.name, ev, args.out_dir)
    else:
        res = run_cpu(args.asset_dir, args.name, args.mode, ev)
    out_file = args.out_dir / f"{args.name}-{args.mode}.json"
    out_file.write_text(json.dumps(res, indent=2) + "\n")
    print(
        f"[{args.name:10s} {args.mode:6s}] lat p50={res['latency_ms']['p50']:.3f} p95={res['latency_ms']['p95']:.3f} ms | cpu p50={res['cpu_ms']['p50']:.3f} ms"
    )


if __name__ == "__main__":
    main()
