"""단일 스트림의 배치 축만 고정한 320ms Encoder 검증 후보를 생성한다."""

import argparse
import json
from pathlib import Path

from edge_asr.artifacts import digest


def specialize(source, target, *, refresh_shapes=False):
    import onnx

    model = onnx.load(source)
    graph = model.graph
    x = graph.input[0]
    dims = x.type.tensor_type.shape.dim
    if x.name != "x" or [dim.dim_param or dim.dim_value for dim in dims] != ["N", 45, 80]:
        raise ValueError("320ms Encoder의 동적 N, 45, 80 입력이 필요합니다.")
    states = [entry for entry in graph.input if entry.name == "processed_lens"]
    if len(graph.input) != 117 or len(states) != 1:
        raise ValueError("기존 스트리밍 상태 계약과 입력 수가 다릅니다.")
    changed = {}
    removed_value_info = len(graph.value_info) if refresh_shapes else 0
    if refresh_shapes:
        # Exported intermediate annotations include the lengths before downsample padding.
        del graph.value_info[:]
    for entry in (*graph.input, *graph.output, *graph.value_info):
        for axis, dim in enumerate(entry.type.tensor_type.shape.dim):
            if dim.dim_param == "N":
                dim.dim_value = 1
                changed.setdefault(entry.name, []).append(axis)
    onnx.checker.check_model(model)
    with target.open("xb") as output:
        output.write(model.SerializeToString())
    return {
        "onnx_version": onnx.__version__,
        "source_sha256": digest(source),
        "candidate_sha256": digest(target),
        "changed_axes": changed,
        "removed_value_info": removed_value_info,
        "nodes": len(graph.node),
        "initializers": len(graph.initializer),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--refresh-shapes", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            specialize(args.source, args.output, refresh_shapes=args.refresh_shapes), indent=2
        )
    )


if __name__ == "__main__":
    main()
