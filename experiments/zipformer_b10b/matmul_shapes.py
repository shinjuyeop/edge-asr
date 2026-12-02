"""실제 ARM Encoder의 MatMul 차원과 대표 융합 연산을 추출한다."""

import argparse
import json
from collections import Counter, defaultdict
from math import prod
from pathlib import Path

from edge_asr.artifacts import digest


def trace_events(path):
    with path.open() as stream:
        for line in stream:
            row = line.strip().removesuffix(",")
            if row.startswith("{"):
                yield json.loads(row)


def shapes(args):
    stack_names = json.loads(args.graph_inspection.read_text())["stacks"]
    membership = {}
    for stack, group in enumerate(stack_names, 1):
        for name in group["nodes"]:
            membership.setdefault(name, []).append(stack)
    counts, timings, nodes = Counter(), Counter(), defaultdict(Counter)
    operators, active_threads = Counter(), Counter()
    runs = 0
    for event in trace_events(args.trace):
        params = event.get("args", {})
        if event["cat"] == "Session" and event["name"] == "model_run":
            runs += 1
        if event["cat"] != "Node" or not event["name"].endswith("_kernel_time"):
            continue
        name = event["name"].removesuffix("_kernel_time")
        stack = membership.get(name, [])
        if len(stack) != 1 or stack[0] not in (3, 4, 5):
            continue
        op = params.get("op_name")
        operators[op] += event["dur"]
        if op != "DynamicQuantizeMatMul":
            continue
        a = params.get("input_type_shape", [{}])[0].get("float")
        b = params.get("output_type_shape", [{}])[0].get("float")
        if not a or not b:
            continue
        key = (stack[0], prod(a[:-1]), b[-1], a[-1])
        counts[key] += 1
        timings[key] += event["dur"]
        nodes[key][name] += 1
        scheduling = params.get("thread_scheduling_stats") or {}
        if isinstance(scheduling, dict):
            sub = scheduling.get("sub_threads") or {}
            active_threads[sum((row.get("num_run") or 0) > 0 for row in sub.values())] += 1
    rows = [
        {
            "stack": key[0],
            "m": key[1],
            "n": key[2],
            "k": key[3],
            "calls": count,
            "kernel_us_sum": timings[key],
            "nodes": sorted(nodes[key]),
        }
        for key, count in counts.most_common()
    ]
    rows.sort(key=lambda row: row["kernel_us_sum"], reverse=True)
    return {
        "measure_scope": "arm64_saved_ort_node_trace_stack_exact_name_matches",
        "encoder_runs": runs,
        "trace_sha256": digest(args.trace),
        "stack_inspection_sha256": digest(args.graph_inspection),
        "stack_operator_kernel_us_sum": operators,
        "matmul_shapes": rows,
        "sub_threads_with_work_histogram": active_threads,
    }


def extract(rows, graph_path, output):
    import onnx
    from onnx import TensorProto, helper

    graph = onnx.load(graph_path).graph
    nodes = {x.name: x for x in graph.node}
    constants = {x.name: x for x in graph.initializer}
    output.mkdir(exist_ok=False, parents=True)
    probes = []
    seen = set()
    for row in rows:
        shape = row["m"], row["n"], row["k"]
        if shape in seen:
            continue
        candidate = next(
            (
                nodes[name]
                for name in row["nodes"]
                if name in nodes
                and nodes[name].op_type == "DynamicQuantizeMatMul"
                and all(not key or key in constants for key in nodes[name].input[1:])
            ),
            None,
        )
        if candidate is None:
            continue
        m, n, k = shape
        initials = [constants[key] for key in candidate.input[1:] if key]
        weight = initials[0]
        if list(weight.dims) != [k, n]:
            continue
        label = f"m{m}-n{n}-k{k}"
        node = helper.make_node(
            "DynamicQuantizeMatMul",
            ["x", *candidate.input[1:]],
            ["out"],
            domain="com.microsoft",
        )
        model = helper.make_model(
            helper.make_graph(
                [node],
                label,
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [m, 1, k])],
                [helper.make_tensor_value_info("out", TensorProto.FLOAT, [m, 1, n])],
                initializer=initials,
            ),
            opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
            ir_version=10,
        )
        path = output / (label + ".onnx")
        with path.open("xb") as f:
            f.write(model.SerializeToString())
        probes.append(
            {
                "label": label,
                "node": candidate.name,
                "shape": shape,
                "weight_dtype": TensorProto.DataType.Name(weight.data_type),
                "weight_bytes": len(weight.raw_data),
                "weight_scale_shape": list(initials[1].dims),
                "sha256": digest(path),
            }
        )
        seen.add(shape)
        if len(probes) == 4:
            break
    if not probes:
        raise ValueError("실제 가중치가 있는 대표 융합 연산을 추출하지 못했습니다.")
    return probes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("graph_inspection", type=Path)
    parser.add_argument("--optimized", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if bool(args.optimized) != bool(args.output):
        parser.error("--optimized와 --output은 함께 사용합니다.")
    report = shapes(args)
    if args.output:
        report["isolated_probes"] = extract(report["matmul_shapes"], args.optimized, args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
