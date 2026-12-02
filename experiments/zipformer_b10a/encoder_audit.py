"""ONNX Runtime의 최적화 그래프와 동일한 진행 상태에서의 Encoder 출력을 대조한다."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from edge_asr.artifacts import digest
from edge_asr.metrics import distribution


def inventory(path):
    import onnx

    graph = onnx.load(path).graph
    return {
        "nodes": len(graph.node),
        "operators": dict(Counter(node.op_type for node in graph.node)),
        "initializers_bytes": sum(len(value.raw_data) for value in graph.initializer),
        "sha256": digest(path),
    }


def compare(args):
    import numpy as np
    import onnxruntime as ort

    sessions, graphs = {}, {}
    for label, path in (("baseline", args.baseline), ("candidate", args.candidate)):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        optimized = args.graph_dir / f"{label}.onnx"
        if optimized.exists():
            raise FileExistsError(optimized)
        options.optimized_model_filepath = str(optimized)
        sessions[label] = ort.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )
        graphs[label] = inventory(optimized)
    original = sessions["baseline"]
    inputs = {
        row.name: np.zeros(
            [dim if isinstance(dim, int) else 1 for dim in row.shape],
            np.float32 if row.type == "tensor(float)" else np.int64,
        )
        for row in original.get_inputs()
    }
    activations = (
        np.random.default_rng(122).normal(0, 1, (32, *inputs["x"].shape)).astype(np.float32)
    )
    differences = {}
    wall = {label: [] for label in sessions}
    cpu = {label: [] for label in sessions}
    for chunk, x in enumerate(activations):
        inputs["x"] = np.zeros_like(x) if 12 <= chunk < 17 else x
        order = list(sessions) if chunk % 2 == 0 else list(reversed(sessions))
        outputs = {}
        for label in order:
            started_cpu, started_wall = time.process_time(), time.perf_counter()
            outputs[label] = sessions[label].run(None, inputs)
            if chunk >= 4:
                wall[label].append(time.perf_counter() - started_wall)
                cpu[label].append(time.process_time() - started_cpu)
        for output, baseline, candidate in zip(
            original.get_outputs(), outputs["baseline"], outputs["candidate"], strict=True
        ):
            field = differences.setdefault(
                output.name,
                {"max_abs": 0.0, "max_mae": 0.0, "max_relative": 0.0, "bitwise_equal": True},
            )
            delta = np.abs(baseline.astype(np.float64) - candidate)
            field["max_abs"] = max(field["max_abs"], float(np.max(delta)))
            field["max_mae"] = max(field["max_mae"], float(np.mean(delta)))
            field["max_relative"] = max(
                field["max_relative"], float(np.max(delta / np.maximum(np.abs(baseline), 1e-6)))
            )
            field["bitwise_equal"] &= baseline.tobytes() == candidate.tobytes()
        # Both arms receive the same baseline cache, including for the post-silence checks.
        for row, value in zip(original.get_inputs()[1:], outputs["baseline"][1:], strict=True):
            inputs[row.name] = value
    return {
        "ort": ort.__version__,
        "graphs": graphs,
        "outputs": differences,
        "method": {
            "chunks": len(activations),
            "zero_feature_chunks": [12, 16],
            "warmup_chunks": 4,
            "feature_bytes": inputs["x"].nbytes,
            "cache_bytes": sum(x.nbytes for key, x in inputs.items() if key != "x"),
            "scope": "isolated_encoder_same_activation_and_cache",
        },
        "timing": {
            label: {
                "wall_s": distribution(wall[label], include_p99=True),
                "cpu_s": distribution(cpu[label], include_p99=True),
            }
            for label in sessions
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--graph-dir", type=Path)
    args = parser.parse_args()
    report = (
        compare(args)
        if args.graph_dir
        else {"baseline": inventory(args.baseline), "candidate": inventory(args.candidate)}
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
