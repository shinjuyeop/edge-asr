"""Screen backend coverage and numeric parity for the actual FP32 FFN export on Host."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
    XNNPACKQuantizer,
    get_symmetric_quantization_config,
)
from executorch.exir import to_edge_transform_and_lower
from executorch.runtime import Runtime
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

from edge_asr.artifacts import digest
from experiments.zipformer_b11.checkpoint import prepare


def operations(graph):
    return [str(n.target) for n in graph.graph.nodes if n.op == "call_function"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("taps", type=Path)
    parser.add_argument("pte", type=Path)
    parser.add_argument("--per-channel", action="store_true")
    args = parser.parse_args()
    _, model, inputs = prepare(args.checkpoint, args.taps / "ffn-0-x.f32")
    expected = torch.frombuffer(
        bytearray((args.taps / "ffn-0-y.f32").read_bytes()), dtype=torch.float32
    ).reshape_as(inputs)
    with torch.no_grad():
        fp = torch.export.export(model, (inputs[0],), strict=True)
        quantizer = XNNPACKQuantizer().set_global(
            get_symmetric_quantization_config(is_dynamic=True, is_per_channel=args.per_channel)
        )
        annotated = prepare_pt2e(fp.module(), quantizer)
        for x in inputs:
            annotated(x)
        candidate = torch.export.export(convert_pt2e(annotated), (inputs[0],), strict=True)
        edge = to_edge_transform_and_lower(candidate, partitioner=[XnnpackPartitioner()])
        detail = {
            "executorch": version("executorch"),
            "torchao": version("torchao"),
            "scope": "Host XNNPACK dynamic W8A8 PT2E",
            "weight_granularity": "per_channel" if args.per_channel else "per_tensor",
            "quantized_ops": operations(candidate),
            "lowered_ops": operations(edge.exported_program()),
        }
        try:
            plan = edge.to_executorch()
        except RuntimeError as error:
            print(json.dumps({**detail, "status": "export_blocked", "error": str(error)}, indent=2))
            return 1
        with args.pte.open("xb") as file:
            file.write(plan.buffer)
        program = Runtime.get().load_program(args.pte)
        forward = program.load_method("forward")
        if forward is None:
            raise ValueError("Missing lowered FFN method")
        values = torch.stack([forward.execute((x,))[0].clone() for x in inputs])
    error = (values - expected).abs().double()
    print(
        json.dumps(
            {
                **detail,
                "status": "completed",
                "pte_bytes": args.pte.stat().st_size,
                "pte_sha256": digest(args.pte),
                "maximum_absolute_difference_vs_deployed_ort": float(error.max()),
                "rmse_vs_deployed_ort": float(error.square().mean().sqrt()),
                "bit_different_values": int(
                    (values.view(torch.int32) != expected.view(torch.int32)).sum()
                ),
                "values": values.numel(),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
