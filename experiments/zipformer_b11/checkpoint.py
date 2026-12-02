"""Check the publisher FP32 FFN and torch.export independently of backend lowering."""

import argparse
import json
from pathlib import Path

import torch

from edge_asr.artifacts import digest

CHECKPOINT_SHA256 = "55aadb7d30adfd3e51bdca3ffbbaff9889be4acba45a2fc12455b492f25bb85a"
PREFIX = "encoder.encoders.3.encoder.layers.0.feed_forward3"


class FeedForward(torch.nn.Module):
    def __init__(self, state):
        super().__init__()
        self.in_proj = torch.nn.Linear(768, 2560)
        self.out_proj = torch.nn.Linear(2560, 768)
        self.load_state_dict(
            {key.removeprefix(PREFIX + "."): value for key, value in state.items()}
        )

    def forward(self, x):
        x = self.in_proj(x)
        shifted = x - 4
        logged = torch.log(torch.exp(shifted) + 1)
        x = torch.where(logged == float("inf"), shifted, logged) - x * 0.08 - 0.035
        return self.out_proj(x)


def correspondence(module, assets, info):
    report = {}
    for tag, linear in (("in", module.in_proj), ("out", module.out_proj)):
        packed = torch.frombuffer(bytearray((assets / f"{tag}.i8").read_bytes()), dtype=torch.int8)
        packed = packed.reshape(linear.weight.shape)
        data = torch.frombuffer(
            bytearray((assets / f"{tag}.f32").read_bytes()), dtype=torch.float32
        )
        scale, bias = data[0], data[1:]
        quant = torch.round(linear.weight / scale).clamp(-127, 127).to(torch.int8)
        report[tag] = {
            "weight_shape": list(linear.weight.shape),
            "onnx_scale": float(scale),
            "bias_bitwise_equal": bool(torch.equal(bias, linear.bias)),
            "fp32_requantization_match": int((quant == packed).sum()),
            "weight_elements": packed.numel(),
            "max_dequant_error": float(
                torch.max(torch.abs(linear.weight - packed.float() * scale))
            ),
        }
    return {**info, "weight_correspondence": report}


def prepare(checkpoint, activations):
    if digest(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("Publisher checkpoint hash changed")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)["model"]
    weights = {key: value for key, value in state.items() if key.startswith(PREFIX + ".")}
    model = FeedForward(weights).eval()
    inputs = torch.frombuffer(bytearray(activations.read_bytes()), dtype=torch.float32)
    return state, model, inputs.reshape(-1, 2, 1, 768)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("assets", type=Path, help="Extracted Stack 4 / FFN3 projection files")
    parser.add_argument("activations", type=Path, help="Captured ffn-0-x.f32")
    args = parser.parse_args()
    state, model, inputs = prepare(args.checkpoint, args.activations)
    with torch.no_grad():
        graph = torch.export.export(model, (inputs[0],), strict=True)
        executable = graph.module()
        differences = sum(not torch.equal(model(x), executable(x)) for x in inputs)
        print(
            json.dumps(
                correspondence(
                    model,
                    args.assets,
                    {
                        "torch": torch.__version__,
                        "checkpoint_sha256": CHECKPOINT_SHA256,
                        "model_tensors": len(state),
                        "samples": len(inputs),
                        "eager_export_sample_differences": differences,
                        "ops": [
                            str(n.target) for n in graph.graph.nodes if n.op == "call_function"
                        ],
                    },
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
