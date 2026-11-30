"""RP5 1.5GHz 실측: s3_l0_tail2, s4_l0_tail2(8b/4b) 단독 Hailo vs CPU B0 + 복수 HEF(ROUND_ROBIN) 전환 비용."""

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


def bench_tail2_hailo(name, tag, cache_key, ev, t2):
    hef_path = B6 / f"{name}.hef"
    if not hef_path.exists():
        print(f"SKIP {name}: not found")
        return
    pmap = json.loads((B6 / f"{name}.ports.json").read_text())
    N = len(ev["x"])
    with ExitStack() as stack:
        p = VDevice.create_params()
        p.scheduling_algorithm = HailoSchedulingAlgorithm.NONE
        dev = stack.enter_context(VDevice(p))
        hef = HEF(str(hef_path))
        grp = dev.configure(hef, ConfigureParams.create_from_hef(hef, HailoStreamInterface.PCIe))[0]
        pipe = stack.enter_context(
            InferVStreams(
                grp,
                InputVStreamParams.make_from_network_group(grp, format_type=FormatType.UINT8),
                OutputVStreamParams.make_from_network_group(grp, format_type=FormatType.UINT8),
            )
        )
        stack.enter_context(grp.activate(grp.create_params()))
        ins = [
            (
                v.name,
                pmap["inputs"][v.name],
                tuple(v.shape),
                float(v.quant_info.qp_scale),
                float(v.quant_info.qp_zp),
            )
            for v in hef.get_input_vstream_infos()
        ]
        outs = [
            (
                v.name,
                pmap["outputs"][v.name],
                tuple(v.shape),
                float(v.quant_info.qp_scale),
                float(v.quant_info.qp_zp),
            )
            for v in hef.get_output_vstream_infos()
        ]

        def step(i):
            tb = time.perf_counter_ns()
            feed = {}
            for vn, orig, sh, sc, zp in ins:
                if orig == "x_orig":
                    arr = ev[f"{tag}_in"][i]
                elif orig == "x_in":
                    arr = t2[f"eval_{tag}_mid"][i]
                else:
                    arr = np.transpose(ev[cache_key][i], (0, 2, 1))[:, :, None, :]
                feed[vn] = np.ascontiguousarray(
                    np.clip(np.rint(arr.reshape(1, *sh) / sc + zp), 0, 255), dtype=np.uint8
                )
            tp = time.perf_counter_ns()
            res = pipe.infer(feed)
            tr = time.perf_counter_ns()
            deq = {orig: (res[vn].astype(np.float32) - zp) * sc for vn, orig, sh, sc, zp in outs}
            te = time.perf_counter_ns()
            return deq, (tp - tb, tr - tp, te - tr)

        for i in range(10):
            step(i % N)
        lat, cpu, stg, xs = [], [], [], []
        for r in range(3):
            for i in range(N):
                t0 = time.perf_counter_ns()
                c0 = time.process_time_ns()
                deq, parts = step(i)
                cpu.append((time.process_time_ns() - c0) / 1e6)
                lat.append((time.perf_counter_ns() - t0) / 1e6)
                stg.append([x / 1e6 for x in parts])
                if r == 0:
                    xs.append(deq["x_out"][0])
        xs = np.stack(xs, axis=0)
        ref = t2[f"eval_{tag}_out"]
        diff = xs - ref
        cos = float(np.sum(xs * ref) / (np.linalg.norm(xs) * np.linalg.norm(ref)))
        mae = float(np.mean(np.abs(diff)))
        rel = float(np.linalg.norm(diff) / np.linalg.norm(ref))
        sa = np.asarray(stg)
        p50, p95, cp50, ap50 = (
            float(np.percentile(lat, 50)),
            float(np.percentile(lat, 95)),
            float(np.percentile(cpu, 50)),
            float(np.percentile(sa[:, 1], 50)),
        )
        rec = {
            "candidate": name,
            "mode": "hailo",
            "hef_bytes": hef_path.stat().st_size,
            "lat_p50": p50,
            "lat_p95": p95,
            "cpu_p50": cp50,
            "pack_p50": float(np.percentile(sa[:, 0], 50)),
            "api_p50": ap50,
            "deq_p50": float(np.percentile(sa[:, 2], 50)),
            "eval_max": float(np.max(np.abs(diff))),
            "eval_mae": mae,
            "eval_rel_l2": rel,
            "eval_cos": cos,
        }
        (OUT / f"{name}-hailo.json").write_text(json.dumps(rec, indent=2))
        print(
            f"[{name:15s} hailo ] lat={p50:.3f}/{p95:.3f}ms (api={ap50:.3f}) cpu={cp50:.3f}ms | MAE={mae:.5f} relL2={rel:.4f} cos={cos:.5f}"
        )


def bench_multi_hef_switch(label, hef_a_path, hef_b_path):
    """두 Single-Context HEF를 ROUND_ROBIN 공유 VDevice에서 교대 실행할 때의 실제 전환+추론 비용 측정."""
    with ExitStack() as stack:
        p = VDevice.create_params()
        p.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
        p.multi_process_service = False
        dev = stack.enter_context(VDevice(p))
        hef_a = HEF(str(hef_a_path))
        hef_b = HEF(str(hef_b_path))
        grp_a = dev.configure(
            hef_a, ConfigureParams.create_from_hef(hef_a, HailoStreamInterface.PCIe)
        )[0]
        grp_b = dev.configure(
            hef_b, ConfigureParams.create_from_hef(hef_b, HailoStreamInterface.PCIe)
        )[0]
        pipe_a = stack.enter_context(
            InferVStreams(
                grp_a,
                InputVStreamParams.make_from_network_group(grp_a, format_type=FormatType.UINT8),
                OutputVStreamParams.make_from_network_group(grp_a, format_type=FormatType.UINT8),
            )
        )
        pipe_b = stack.enter_context(
            InferVStreams(
                grp_b,
                InputVStreamParams.make_from_network_group(grp_b, format_type=FormatType.UINT8),
                OutputVStreamParams.make_from_network_group(grp_b, format_type=FormatType.UINT8),
            )
        )
        feed_a = {
            v.name: np.zeros((1, *v.shape), dtype=np.uint8) for v in hef_a.get_input_vstream_infos()
        }
        feed_b = {
            v.name: np.zeros((1, *v.shape), dtype=np.uint8) for v in hef_b.get_input_vstream_infos()
        }
        # Warmup
        for _ in range(5):
            pipe_a.infer(feed_a)
            pipe_b.infer(feed_b)
        ta, tb, tot = [], [], []
        for _ in range(50):
            t0 = time.perf_counter_ns()
            pipe_a.infer(feed_a)
            t1 = time.perf_counter_ns()
            pipe_b.infer(feed_b)
            t2 = time.perf_counter_ns()
            ta.append((t1 - t0) / 1e6)
            tb.append((t2 - t1) / 1e6)
            tot.append((t2 - t0) / 1e6)
        rec = {
            "pair": label,
            "hef_a_bytes": Path(hef_a_path).stat().st_size,
            "hef_b_bytes": Path(hef_b_path).stat().st_size,
            "a_p50_ms": float(np.percentile(ta, 50)),
            "b_p50_ms": float(np.percentile(tb, 50)),
            "pair_p50_ms": float(np.percentile(tot, 50)),
            "pair_p95_ms": float(np.percentile(tot, 95)),
        }
        (OUT / f"multihef-{label}.json").write_text(json.dumps(rec, indent=2))
        print(
            f"[MULTI-HEF {label:20s}] A={rec['a_p50_ms']:.3f}ms + B={rec['b_p50_ms']:.3f}ms -> pair p50={rec['pair_p50_ms']:.3f}ms (p95={rec['pair_p95_ms']:.3f}ms)"
        )


def main():
    ev = dict(np.load(B6 / "calib/eval-tensors.npz"))
    t2 = dict(np.load(B6 / "b0-subgraphs/tail2-tensors.npz"))
    bench_tail2_hailo("s3_l0_tail2", "s3", "cached_conv2_4", ev, t2)
    bench_tail2_hailo("s4_l0_tail2", "s4", "cached_conv2_8", ev, t2)
    bench_tail2_hailo("s4_l0_tail2_c4", "s4", "cached_conv2_8", ev, t2)
    a3n_hef = ROOT / "models/zipformer-b3-20261130-01/a3n.hef"
    if (B6 / "s3_l0_tail2.hef").exists():
        bench_multi_hef_switch("a3n_plus_s3tail2", a3n_hef, B6 / "s3_l0_tail2.hef")
    if (B6 / "s4_l0_tail2.hef").exists():
        bench_multi_hef_switch("a3n_plus_s4tail2", a3n_hef, B6 / "s4_l0_tail2.hef")


if __name__ == "__main__":
    main()
