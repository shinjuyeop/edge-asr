"""RP5 1.5GHz 단독 실측: A3n 개선본(H0/a16stem/a16body) + s1_l0/s4_l0 eval(98) & seq(196 closed-loop) 정확도."""

import json
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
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

ROOT = Path("/home/deepet/projects/edge-asr")
B6 = ROOT / "models/zipformer-b6a-20261130-01"
OUT = ROOT / "results/optimization/zipformer-b6a-20261130-01/standalone-1500"
OUT.mkdir(parents=True, exist_ok=True)


def metrics(pred, ref):
    diff = pred - ref
    norm_ref = float(np.linalg.norm(ref))
    norm_pred = float(np.linalg.norm(pred))
    cos = float(np.sum(pred * ref) / (norm_pred * norm_ref + 1e-12))
    return {
        "max_abs": float(np.max(np.abs(diff))),
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "rel_l2": float(np.linalg.norm(diff) / (norm_ref + 1e-12)),
        "cosine": cos,
    }


def bench_a3n(label, hef_path, ev):
    N = len(ev["x"])
    with ExitStack() as stack:
        t0 = time.perf_counter()
        p = VDevice.create_params()
        p.scheduling_algorithm = HailoSchedulingAlgorithm.NONE
        dev = stack.enter_context(VDevice(p))
        hef = HEF(str(hef_path))
        grp = dev.configure(hef, ConfigureParams.create_from_hef(hef, HailoStreamInterface.PCIe))[0]
        inp = InputVStreamParams.make_from_network_group(grp, format_type=FormatType.UINT8)
        outp = OutputVStreamParams.make_from_network_group(grp, format_type=FormatType.UINT8)
        pipe = stack.enter_context(InferVStreams(grp, inp, outp))
        stack.enter_context(grp.activate(grp.create_params()))
        init_s = time.perf_counter() - t0
        ins = list(hef.get_input_vstream_infos())
        outs = list(hef.get_output_vstream_infos())
        in_x = [v for v in ins if tuple(v.shape) == (45, 80, 1)][0]
        in_c = [v for v in ins if tuple(v.shape) == (3, 19, 128)][0]
        out_y = [v for v in outs if tuple(v.shape) == (16, 1, 192)][0]
        out_c = [v for v in outs if tuple(v.shape) == (3, 19, 128)][0]

        def step(i):
            tb = time.perf_counter_ns()
            x = ev["x"][i].reshape(1, 45, 80, 1)
            c = np.transpose(ev["embed_states"][i], (0, 2, 3, 1))
            qx = np.ascontiguousarray(
                np.clip(np.rint(x / in_x.quant_info.qp_scale + in_x.quant_info.qp_zp), 0, 255),
                dtype=np.uint8,
            )
            qc = np.ascontiguousarray(
                np.clip(np.rint(c / in_c.quant_info.qp_scale + in_c.quant_info.qp_zp), 0, 255),
                dtype=np.uint8,
            )
            tp = time.perf_counter_ns()
            res = pipe.infer({in_x.name: qx, in_c.name: qc})
            tr = time.perf_counter_ns()
            y = (
                res[out_y.name].astype(np.float32) - out_y.quant_info.qp_zp
            ) * out_y.quant_info.qp_scale
            nc = (
                res[out_c.name].astype(np.float32) - out_c.quant_info.qp_zp
            ) * out_c.quant_info.qp_scale
            te = time.perf_counter_ns()
            return y, nc, (tp - tb, tr - tp, te - tr, te - tb)

        for i in range(10):
            step(i % N)
        lat, cpu, stg, ys = [], [], [], []
        for r in range(3):
            for i in range(N):
                t0 = time.perf_counter_ns()
                c0 = time.process_time_ns()
                y, nc, parts = step(i)
                cpu.append((time.process_time_ns() - c0) / 1e6)
                lat.append((time.perf_counter_ns() - t0) / 1e6)
                stg.append([p / 1e6 for p in parts])
                if r == 0:
                    ys.append(y[0])
        ys = np.stack(ys, axis=0)
        m = metrics(ys, ev["s1_in"])
        stg_arr = np.asarray(stg)
        rec = {
            "candidate": label,
            "hef_bytes": Path(hef_path).stat().st_size,
            "init_s": init_s,
            "lat_p50": float(np.percentile(lat, 50)),
            "lat_p95": float(np.percentile(lat, 95)),
            "cpu_p50": float(np.percentile(cpu, 50)),
            "pack_p50": float(np.percentile(stg_arr[:, 0], 50)),
            "api_p50": float(np.percentile(stg_arr[:, 1], 50)),
            "deq_p50": float(np.percentile(stg_arr[:, 2], 50)),
            "eval_metrics": m,
        }
        (OUT / f"{label}-hailo.json").write_text(json.dumps(rec, indent=2))
        print(
            f"[{label:12s}] lat={rec['lat_p50']:.3f}/{rec['lat_p95']:.3f}ms "
            f"(pack={rec['pack_p50']:.3f} api={rec['api_p50']:.3f} deq={rec['deq_p50']:.3f}) "
            f"cpu={rec['cpu_p50']:.3f}ms | MAE={m['mae']:.5f} relL2={m['rel_l2']:.4f} cos={m['cosine']:.5f}"
        )


def build_mask_nhwc(mask_1_128, mask_step, H, T_len):
    full = np.concatenate([mask_1_128, np.zeros((1, 16), dtype=bool)], axis=1)
    sl = full[:, ::mask_step]
    mf = np.where(sl, -20.0, 0.0).astype(np.float32)
    mh = np.tile(mf, (1, H))
    return np.ascontiguousarray(np.repeat(mh[:, None, None, :], T_len, axis=1))


def eval_encoder_closed_loop(name, gidx, T_len, H, mstep, in_key, out_key, ev, seq):
    hef_path = B6 / f"{name}.hef"
    pmap = json.loads((B6 / f"{name}.ports.json").read_text())
    in_map, out_map = pmap["inputs"], pmap["outputs"]
    with ExitStack() as stack:
        p = VDevice.create_params()
        p.scheduling_algorithm = HailoSchedulingAlgorithm.NONE
        dev = stack.enter_context(VDevice(p))
        hef = HEF(str(hef_path))
        grp = dev.configure(hef, ConfigureParams.create_from_hef(hef, HailoStreamInterface.PCIe))[0]
        inp = InputVStreamParams.make_from_network_group(grp, format_type=FormatType.UINT8)
        outp = OutputVStreamParams.make_from_network_group(grp, format_type=FormatType.UINT8)
        pipe = stack.enter_context(InferVStreams(grp, inp, outp))
        stack.enter_context(grp.activate(grp.create_params()))
        in_specs = [
            (
                v.name,
                in_map[v.name],
                tuple(v.shape),
                float(v.quant_info.qp_scale),
                float(v.quant_info.qp_zp),
            )
            for v in hef.get_input_vstream_infos()
        ]
        out_specs = [
            (
                v.name,
                out_map[v.name],
                tuple(v.shape),
                float(v.quant_info.qp_scale),
                float(v.quant_info.qp_zp),
            )
            for v in hef.get_output_vstream_infos()
        ]

        def run_one(raw_map):
            feed = {}
            for vn, orig, sh, sc, zp in in_specs:
                arr = raw_map[orig].reshape(1, *sh)
                feed[vn] = np.ascontiguousarray(
                    np.clip(np.rint(arr / sc + zp), 0, 255), dtype=np.uint8
                )
            res = pipe.infer(feed)
            return {
                orig: (res[vn].astype(np.float32) - zp) * sc for vn, orig, sh, sc, zp in out_specs
            }

        def pack_from_npz(data, idx):
            d = {
                "x_in": data[in_key][idx],
                "attn_mask": build_mask_nhwc(data["mask"][idx], mstep, H, T_len),
                f"cached_key_{gidx}": data[f"cached_key_{gidx}"][idx][None, :, :, :],
                f"cached_nonlin_attn_{gidx}": data[f"cached_nonlin_attn_{gidx}"][idx][:, 0, :, :][
                    :, :, None, :
                ],
                f"cached_val1_{gidx}": data[f"cached_val1_{gidx}"][idx][None, :, :, :],
                f"cached_val2_{gidx}": data[f"cached_val2_{gidx}"][idx][None, :, :, :],
                f"cached_conv1_{gidx}": np.transpose(data[f"cached_conv1_{gidx}"][idx], (0, 2, 1))[
                    :, :, None, :
                ],
                f"cached_conv2_{gidx}": np.transpose(data[f"cached_conv2_{gidx}"][idx], (0, 2, 1))[
                    :, :, None, :
                ],
            }
            return d

        # 1) Open-loop on 98 eval samples (compare against B0 output from next-layer input or saved ref)
        # Note: eval-tensors has s1_in, s1_out, s4_in, s4_out (s1_l0 out needs b0-subgraph ref if not in npz)
        eval_xs = []
        for i in range(len(ev["x"])):
            o = run_one(pack_from_npz(ev, i))
            eval_xs.append(o["x_out"][0])
        eval_xs = np.stack(eval_xs, axis=0)

        # 2) Closed-loop on 196 sequential steps: feed OWN output caches back as next step input!
        M = len(seq["x"])
        state = pack_from_npz(seq, 0)
        seq_cl_xs = []
        seq_ol_xs = []
        cache_keys = ["key", "nonlin_attn", "val1", "val2", "conv1", "conv2"]
        for i in range(M):
            # Open-loop
            ol_in = pack_from_npz(seq, i)
            o_ol = run_one(ol_in)
            seq_ol_xs.append(o_ol["x_out"][0])
            # Closed-loop
            cl_in = {
                "x_in": seq[in_key][i],
                "attn_mask": build_mask_nhwc(seq["mask"][i], mstep, H, T_len),
            }
            for ck in cache_keys:
                cl_in[f"cached_{ck}_{gidx}"] = state[f"cached_{ck}_{gidx}"]
            o_cl = run_one(cl_in)
            seq_cl_xs.append(o_cl["x_out"][0])
            # Update closed-loop state from Hailo outputs!
            for ck in cache_keys:
                state[f"cached_{ck}_{gidx}"] = o_cl[f"new_cached_{ck}_{gidx}"]
        seq_cl_xs = np.stack(seq_cl_xs, axis=0)
        seq_ol_xs = np.stack(seq_ol_xs, axis=0)
        drift = metrics(seq_cl_xs, seq_ol_xs)
        early_drift = metrics(seq_cl_xs[:32], seq_ol_xs[:32])
        late_drift = metrics(seq_cl_xs[-32:], seq_ol_xs[-32:])
        np.save(OUT / f"{name}-eval-x.npy", eval_xs)
        np.save(OUT / f"{name}-seq-cl-x.npy", seq_cl_xs)
        np.save(OUT / f"{name}-seq-ol-x.npy", seq_ol_xs)
        rec = {
            "candidate": name,
            "seq_steps": M,
            "closed_vs_open_all": drift,
            "closed_vs_open_first32": early_drift,
            "closed_vs_open_last32": late_drift,
        }
        (OUT / f"{name}-closed-loop.json").write_text(json.dumps(rec, indent=2))
        print(
            f"[{name:8s} closed-loop 196 steps] vs open-loop: "
            f"all MAE={drift['mae']:.5f} cos={drift['cosine']:.5f} | "
            f"first32 cos={early_drift['cosine']:.5f} | last32 cos={late_drift['cosine']:.5f}"
        )


def main():
    ev = dict(np.load(B6 / "calib/eval-tensors.npz"))
    seq = dict(np.load(B6 / "calib/seq-tensors.npz"))
    bench_a3n("a3n-h0", ROOT / "models/zipformer-b3-20261130-01/a3n.hef", ev)
    bench_a3n("a3n-a16stem", B6 / "a3n-a16stem.hef", ev)
    bench_a3n("a3n-a16body", B6 / "a3n-a16body.hef", ev)
    eval_encoder_closed_loop("s1_l0", 0, 16, 4, 1, "s1_in", "s1_l0_out", ev, seq)
    eval_encoder_closed_loop("s4_l0", 8, 2, 8, 8, "s4_in", "s4_l0_out", ev, seq)


if __name__ == "__main__":
    main()
