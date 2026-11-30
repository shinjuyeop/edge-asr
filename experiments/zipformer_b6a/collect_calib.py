"""Stage 4 대표 Calibration 및 분리 평가 텐서(Stack 1, 2, 3, 4 경계 입력·캐시·동적 마스크)를 수집한다."""

import argparse
import hashlib
import json
import tomllib
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto as T
from onnx import helper as h

from edge_asr.adapters.zipformer import ZipformerAdapter
from edge_asr.dataset import load_audio

DATA = Path("data/evaluation/zipformer-e0-20261130-01")
CONFIG = Path("configs/zipformer/b0.toml")

# Collect taps for:
# - mask: /Slice_2_output_0 (bool [1, 128])
# - s1 (layers 0,1): in=/Slice_3_output_0, out=/bypass_1/Add_output_0
# - s2 (layers 2,3): in=/downsample/ReduceSum_output_0, out=/bypass_3/Add_output_0
# - s3_l0 (layer 4): in=/downsample_1/ReduceSum_output_0, out=/bypass_4/Add_output_0
# - s4_l0 (layer 8): in=/downsample_2/ReduceSum_output_0, out=/bypass_8/Add_output_0
# - s4_l1 (layer 9): out=/bypass_9/Add_output_0
TAPS = {
    "mask": ("/Slice_2_output_0", T.BOOL),
    "s1_in": ("/Slice_3_output_0", T.FLOAT),
    "s1_l0_out": ("/bypass/Add_output_0", T.FLOAT),
    "s1_out": ("/bypass_1/Add_output_0", T.FLOAT),
    "s2_in": ("/downsample/ReduceSum_output_0", T.FLOAT),
    "s2_out": ("/bypass_3/Add_output_0", T.FLOAT),
    "s3_in": ("/downsample_1/ReduceSum_output_0", T.FLOAT),
    "s3_l0_out": ("/bypass_4/Add_output_0", T.FLOAT),
    "s4_in": ("/downsample_2/ReduceSum_output_0", T.FLOAT),
    "s4_l0_out": ("/bypass_8/Add_output_0", T.FLOAT),
    "s4_l1_out": ("/bypass_9/Add_output_0", T.FLOAT),
}
KEEP_LAYERS = [0, 1, 2, 3, 4, 8, 9]


def row(name, idx):
    return json.loads((DATA / f"{name}.jsonl").read_text().splitlines()[idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    cfg = tomllib.loads(CONFIG.read_text())["model"]
    adapter = ZipformerAdapter(cfg, 16000, Path.cwd())
    adapter.load()
    m = onnx.load(adapter.model_files["encoder"])
    existing = {o.name for o in m.graph.output}
    for tname, dtype in TAPS.values():
        if tname not in existing:
            m.graph.output.append(h.make_tensor_value_info(tname, dtype, None))

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(m.SerializeToString(), opts, providers=["CPUExecutionProvider"])

    # Calibration WAVs (B3 6 files + 1 low-volume onset file; ZERO overlap with eval or L4!)
    cal_records = [
        row("smoke", 1),  # short response
        row("smoke", 2),  # low volume
        row("pilot", 1),  # read speech
        row("pilot", 15),  # Seoul spontaneous
        row("endpoint", 5),  # 12s silence + resume
        row("long1", 0),  # 57s long streaming
    ]
    # Separated evaluation WAVs (same 3 WAVs as B3, distinct SHA-256!)
    eval_records = [
        row("pilot", 2),
        row("pilot", 4),
        row("endpoint", 4),
    ]
    cal_shas = {r["audio_sha256"] for r in cal_records}
    eval_shas = {r["audio_sha256"] for r in eval_records}
    assert cal_shas.isdisjoint(eval_shas), "Calibration and evaluation WAVs must be disjoint!"

    # Also save full sequential trace of endpoint #4 (separated from cal!) for true closed-loop cache recycling test!
    cache_keys = ["embed_states"] + [
        f"cached_{k}_{l}"
        for l in KEEP_LAYERS
        for k in ["key", "nonlin_attn", "val1", "val2", "conv1", "conv2"]
    ]
    out_names = [o.name for o in sess.get_outputs()]

    meta = {}
    for split, records, max_per_file in [
        ("cal", cal_records, 48),
        ("eval", eval_records, 48),
        ("seq", [row("endpoint", 4)], 999),
    ]:
        buf = {k: [] for k in ["x", *TAPS, *cache_keys]}
        rows_meta = []
        for rec in records:
            p = Path(rec["audio_path"])
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            assert digest == rec["audio_sha256"]
            audio = load_audio(p, 16000)
            pcm = np.frombuffer(audio.samples, dtype=np.float32)
            stream = adapter.start_stream()
            for s in range(0, len(pcm), 1600):
                adapter.feed(stream, pcm[s : s + 1600])
            nsteps = max(0, (len(pcm) // 160 - 46) // 32 + 1)
            # Ensure initial chunks (0, 1, 2, 4, 8) are always included in cal so masked/partial-masked states are well-represented!
            if split == "cal" and nsteps > max_per_file:
                early = set(range(min(8, nsteps)))
                rest = set(np.linspace(0, nsteps - 1, max_per_file - len(early), dtype=int))
                keep = early | rest
            elif nsteps > max_per_file:
                keep = set(np.linspace(0, nsteps - 1, max_per_file, dtype=int))
            else:
                keep = set(range(nsteps))

            states = {
                i.name: np.zeros(
                    [d if isinstance(d, int) else 1 for d in i.shape],
                    np.float32 if i.type == "tensor(float)" else np.int64,
                )
                for i in sess.get_inputs()
                if i.name != "x"
            }
            for step in range(nsteps):
                x = np.array(stream.get_frames(32 * step, 45), dtype=np.float32).reshape(1, 45, 80)
                outs = dict(zip(out_names, sess.run(out_names, {"x": x, **states})))
                if step in keep:
                    buf["x"].append(x.copy())
                    for tk, (tn, _) in TAPS.items():
                        buf[tk].append(outs[tn].copy())
                    for ck in cache_keys:
                        buf[ck].append(states[ck].copy())
                    rows_meta.append(
                        {
                            "id": rec["id"],
                            "wav_sha256": digest,
                            "step": int(step),
                            "processed_lens": int(states["processed_lens"][0]),
                            "masked_128": int(outs["/Slice_2_output_0"].sum()),
                        }
                    )
                states = {k: outs["new_" + k] for k in states}
        np.savez(args.output / f"{split}-tensors.npz", **{k: np.stack(v) for k, v in buf.items()})
        meta[split] = rows_meta
        print(f"Saved {split}: {len(rows_meta)} steps to {args.output / f'{split}-tensors.npz'}")

    (args.output / "calib-meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
