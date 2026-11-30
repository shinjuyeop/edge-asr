"""RP5 동일 표본에서 batch 1 ORT와 상주 Hailo VStreams 호출을 분리 계측한다."""

import argparse
import json
import os
import resource
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np


def summary(values):
    return {
        k: float(v) for k, v in zip(("p50", "p95"), np.percentile(values, [50, 95]), strict=True)
    }


def cpu_function(stack, directory, name, mode):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    model = name
    if mode == "cpu-b0" and (name.startswith("b") or name.startswith("a3")):
        model = "a3-b0" if name.startswith("a3") else name + "-b0"
    if mode == "cpu-b0" and name == "a2":
        model = "a2-b0"
    session = ort.InferenceSession(
        str(directory / (model + ".onnx")), options, providers=["CPUExecutionProvider"]
    )
    names = [i.name for i in session.get_inputs()]

    def infer(x, cache, audit=False):
        if name.startswith("b"):
            data = x if mode == "cpu-b0" else x.transpose(1, 2, 0)[:, :, :, None]
        elif name.startswith("a3") and mode == "cpu-b0" or model == "a2-b0":
            data = x
        else:
            data = x.reshape(1, 1, 45, 80)
        feed = {names[0]: data}
        if len(names) == 2:
            feed = {key: cache if key in ("cache", "embed_states") else data for key in names}
        out = session.run(None, feed)
        if name.startswith("b") and mode == "cpu-fp":
            out[0] = out[0][0, :, :, 0].T[:, None, :]
        return out, []

    return infer, {"library": ort.__version__}


def hailo_function(stack, directory, name):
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

    params = VDevice.create_params()
    params.scheduling_algorithm = HailoSchedulingAlgorithm.NONE
    device = stack.enter_context(VDevice(params))
    hef = HEF(str(directory / (name + ".hef")))
    group = device.configure(hef, ConfigureParams.create_from_hef(hef, HailoStreamInterface.PCIe))[
        0
    ]
    args = [
        factory.make_from_network_group(group, format_type=FormatType.UINT8)
        for factory in (InputVStreamParams, OutputVStreamParams)
    ]
    pipe = stack.enter_context(InferVStreams(group, *args))
    stack.enter_context(group.activate(group.create_params()))

    def layout(info):
        q = info.quant_info
        return {
            "name": info.name,
            "shape": list(info.shape),
            "scale": float(q.qp_scale),
            "zero": float(q.qp_zp),
            "type": str(info.format.type),
            "order": str(info.format.order),
        }

    ins = list(map(layout, hef.get_input_vstream_infos()))
    outs = list(map(layout, hef.get_output_vstream_infos()))
    outs.sort(key=lambda v: v["shape"][-1] == 128 and v["shape"][0] == 3)
    saturation = {i["name"]: [0, 0, 0] for i in ins + outs}

    def infer(x, cache, audit=False):
        begin = time.perf_counter_ns()
        feed = {}
        for spec in ins:
            if spec["shape"] == [3, 19, 128]:
                value = cache.transpose(0, 2, 3, 1)
            else:
                value = x.reshape(1, *spec["shape"])
            feed[spec["name"]] = np.ascontiguousarray(
                np.clip(np.rint(value / spec["scale"] + spec["zero"]), 0, 255), dtype=np.uint8
            )
        packed = time.perf_counter_ns()
        results = pipe.infer(feed)
        returned = time.perf_counter_ns()
        values = []
        for spec in outs:
            raw = results[spec["name"]]
            result = (raw.astype(np.float32) - spec["zero"]) * spec["scale"]
            result = result.reshape(1, *spec["shape"])
            if name.startswith("b"):
                result = result.reshape(-1, 1, result.shape[-1])
            else:
                result = result.transpose(0, 3, 1, 2).copy()
            values.append(result)
        ended = time.perf_counter_ns()
        if audit:
            for key, raw in {**feed, **results}.items():
                counts = saturation[key]
                counts[0] += int(np.count_nonzero(raw == 0))
                counts[1] += int(np.count_nonzero(raw == 255))
                counts[2] += raw.size
        return values, [packed - begin, returned - packed, ended - returned, ended - begin]

    return infer, {"inputs": ins, "outputs": outs, "evaluation_rail_counts": saturation}


def measure(directory, output, name, mode):
    source = name if name.startswith("b") else "x"
    data = np.load(directory / f"eval-{source}.npy", mmap_mode="r")
    caches = np.load(directory / "eval-cache.npy", mmap_mode="r")
    with ExitStack() as stack:
        start = time.perf_counter()
        if mode == "hailo":
            infer, info = hailo_function(stack, directory, name)
        else:
            infer, info = cpu_function(stack, directory, name, mode)
        init = time.perf_counter() - start
        for idx in range(8):
            infer(data[idx], caches[idx])
        latency = []
        cpu_times = []
        stage = []
        output_rows = []
        for idx in list(range(len(data))) * 3:
            start = time.perf_counter_ns()
            cpu = time.process_time_ns()
            values, parts = infer(data[idx], caches[idx])
            cpu_times.append((time.process_time_ns() - cpu) / 1e6)
            latency.append((time.perf_counter_ns() - start) / 1e6)
            if parts:
                stage.append(np.array(parts) / 1e6)
            if len(output_rows) < len(data):
                output_rows.append(values)
        if mode == "hailo":
            for idx in range(len(data)):
                infer(data[idx], caches[idx], audit=True)
        record = dict(
            candidate=name,
            mode=mode,
            initialization_s=init,
            process=os.getpid(),
            warmup=8,
            samples=len(data),
            calls=len(latency),
            latency_ms=summary(latency),
            cpu_ms=summary(cpu_times),
            sum_cpu_ms=sum(cpu_times),
            details=info,
            max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        if stage:
            record["stages_ms"] = {
                name: summary(x)
                for name, x in zip(
                    ["pack_quant", "api", "dequant_layout", "roundtrip"],
                    np.array(stage).T,
                    strict=True,
                )
            }
    for i, values in enumerate(zip(*output_rows, strict=True)):
        np.save(output / f"{name}-{mode}-{i}.npy", np.stack(values))
    (output / f"{name}-{mode}.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("name")
    cli.add_argument("mode", choices=["cpu-b0", "cpu-fp", "hailo"])
    args = cli.parse_args()
    measure(args.directory, args.output, args.name, args.mode)
