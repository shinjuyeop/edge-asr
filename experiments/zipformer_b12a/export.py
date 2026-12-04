"""Strictly re-export the checkpoint via the official icefall streaming entry points."""

import argparse
import importlib.util
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from edge_asr.artifacts import digest, write_json

RECIPE = Path("egs/librispeech/ASR/zipformer")
RECIPE_COMMIT = "380850824ac01049cedcc6cd667fdbc6fd372496"


def load_recipe(root):
    rev = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", root, "diff", "HEAD", "--", RECIPE], text=True)
    if rev != RECIPE_COMMIT or dirty:
        raise ValueError(f"Expected unmodified icefall recipe at {RECIPE_COMMIT}")
    source = root / RECIPE
    sys.path[:0] = [str(source), str(root)]
    spec = importlib.util.spec_from_file_location(
        "icefall_streaming_export", source / "export-onnx-streaming.py"
    )
    recipe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(recipe)
    return recipe


def feature_windows(path, window, hop):
    frames = np.fromfile(path, dtype="<f4").reshape(-1, 45, 80)
    if len(frames) < 3 or not np.array_equal(frames[:-1, 32:], frames[1:, :13]):
        raise ValueError("Expected contiguous B10-C 320ms Fbank windows")
    merged = np.concatenate([frames[:, :32].reshape(-1, 80), frames[-1, 32:]])
    return [np.ascontiguousarray(merged[i : i + window][None]) for i in range(0, 32 * 12, hop)]


def compare_encoder(encoder, filename, windows, chunk):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(filename), options, providers=["CPUExecutionProvider"])
    inputs, outputs = session.get_inputs(), session.get_outputs()
    state_torch = encoder.get_init_states()
    state_eager = encoder.get_init_states()
    state_ort = [s.numpy().copy() for s in state_torch]
    if len(inputs) != len(state_torch) + 1 or len(outputs) != len(inputs):
        raise ValueError("Unexpected streaming ports")
    max_encoder = 0.0
    max_cache = 0.0
    max_eager = 0.0
    failed = []
    max_cache_by_port = np.zeros(len(state_ort))
    with torch.no_grad():
        traced = torch.jit.trace(
            encoder,
            (torch.from_numpy(windows[0]), state_torch),
            strict=False,
            check_trace=False,
        )
    with torch.inference_mode():
        for index, pcm in enumerate(windows, 1):
            y, state_torch = traced(torch.from_numpy(pcm), state_torch)
            eager, state_eager = encoder(torch.from_numpy(pcm), state_eager)
            result = session.run(
                None, {p.name: v for p, v in zip(inputs, [pcm, *state_ort], strict=True)}
            )
            y_ort, *state_ort = result
            if y_ort.shape != (1, chunk // 2, y.shape[-1]) or state_ort[-1].item() != index * chunk:
                raise ValueError("Encoder advancement or processed length changed")
            max_encoder = max(max_encoder, float(np.max(np.abs(y.numpy() - y_ort))))
            max_eager = max(max_eager, float(np.max(np.abs(eager.numpy() - y_ort))))
            for port, (left, right) in enumerate(zip(state_torch, state_ort, strict=True)):
                expected = left.numpy()
                if (
                    expected.shape != right.shape
                    or expected.dtype != right.dtype
                    or not np.isfinite(right).all()
                ):
                    raise ValueError("Unexpected cache output shape, type, or value")
                if np.issubdtype(expected.dtype, np.integer):
                    np.testing.assert_array_equal(expected, right)
                else:
                    delta = float(np.max(np.abs(expected - right)))
                    max_cache = max(max_cache, delta)
                    max_cache_by_port[port] = max(max_cache_by_port[port], delta)
            if not np.allclose(y.numpy(), y_ort, atol=3e-4, rtol=3e-4):
                failed.append(index)
    return {
        "feature_shape": list(windows[0].shape),
        "feature_hop": 2 * chunk,
        "encoder_frames_per_call": chunk // 2,
        "state_ports": len(state_ort),
        "state_bytes": sum(t.nbytes for t in state_ort),
        "checked_chunks": len(windows),
        "final_processed_lens": state_ort[-1].item(),
        "max_abs_encoder": max_encoder,
        "max_abs_cache": max_cache,
        "max_abs_eager_encoder": max_eager,
        "chunks_outside_export_tolerance": failed,
        "largest_cache_differences": {
            outputs[port + 1].name: float(max_cache_by_port[port])
            for port in np.argsort(max_cache_by_port)[-8:][::-1]
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("icefall", type=Path)
    parser.add_argument("architecture", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("tokens", type=Path)
    parser.add_argument("features_320", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--chunk", required=True, type=int)
    parser.add_argument("--existing-fp32", type=Path, help="Check a preserved earlier export")
    args = parser.parse_args()
    recipe_options = json.loads(args.architecture.read_text())
    factors = [int(s) for s in recipe_options["downsampling_factor"].split(",")]
    left = recipe_options["left_context_frames"]
    if args.chunk < 1 or any(args.chunk % factor or left % factor for factor in factors):
        raise ValueError(f"chunk {args.chunk} and left {left} must divide across stacks {factors}")
    if left < max(
        int(k) // 2 * d
        for k, d in zip(recipe_options["cnn_module_kernel"].split(","), factors, strict=True)
    ):
        raise ValueError("Left context is shorter than the causal convolution history")
    if digest(args.checkpoint) != recipe_options.pop("checkpoint_sha256"):
        raise ValueError("Unexpected checkpoint hash")
    model_revision = recipe_options.pop("model_revision")
    torch.set_num_threads(2)
    torch.manual_seed(0)
    recipe = load_recipe(args.icefall.resolve())
    defaults = recipe.get_parser().parse_args([])
    params = recipe.get_params()
    params.update(vars(defaults))
    params.update(recipe_options, chunk_size=str(args.chunk), left_context_frames=str(left))
    token_table = recipe.k2.SymbolTable.from_file(str(args.tokens))
    params.update(
        blank_id=token_table["<blk>"],
        vocab_size=recipe.num_tokens(token_table) + 1,
        causal=True,
        use_transducer=True,
        use_ctc=recipe_options.get("use_ctc", False),
        use_attention_decoder=False,
    )
    model = recipe.get_model(params)
    checkpoint = torch.load(args.checkpoint, weights_only=True, mmap=True, map_location="cpu")
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    recipe.convert_scaled_to_non_scaled(model, inplace=True)
    # The exporter restores the wrapper's previous mode recursively. Start in eval mode
    # so the eager and traced checks after export keep the same inference behavior.
    encoder = recipe.OnnxEncoder(
        model.encoder, model.encoder_embed, model.joiner.encoder_proj
    ).eval()
    decoder = recipe.OnnxDecoder(model.decoder, model.joiner.decoder_proj).eval()
    joiner = recipe.OnnxJoiner(model.joiner.output_linear).eval()
    args.output.mkdir(parents=True, exist_ok=False)
    paths = {}
    with torch.no_grad():
        for name, export, component in (
            ("encoder", recipe.export_encoder_model_onnx, encoder),
            ("decoder", recipe.export_decoder_model_onnx, decoder),
            ("joiner", recipe.export_joiner_model_onnx, joiner),
        ):
            path = args.output / f"{name}.onnx"
            if args.existing_fp32:
                path.hardlink_to(args.existing_fp32 / path.name)
            else:
                export(component, str(path), opset_version=13)
            paths[name] = path
        geometry = compare_encoder(
            encoder,
            paths["encoder"],
            feature_windows(args.features_320, args.chunk * 2 + 13, 2 * args.chunk),
            args.chunk,
        )
    write_json(args.output / "geometry.json", geometry)
    if geometry["chunks_outside_export_tolerance"]:
        raise ValueError(f"Traced PyTorch and the exported Encoder disagree: {geometry}")
    for name, path in paths.items():
        quantize_dynamic(
            path,
            args.output / f"{name}.int8.onnx",
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul", "Gather"] if name == "decoder" else ["MatMul"],
        )
    shutil.copyfile(args.tokens, args.output / "tokens.txt")
    write_json(
        args.output / "export.json",
        {
            "model_revision": model_revision,
            "architecture": recipe_options,
            "geometry": geometry,
            "icefall_commit": RECIPE_COMMIT,
            "torch": str(torch.__version__),
            "quantizer": ort.__version__,
            "files": {p.name: digest(p) for p in sorted(args.output.iterdir())},
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
