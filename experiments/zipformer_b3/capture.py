"""B0 native 특징과 진행 상태에서 개발용 파티션 입력을 수집한다."""

import argparse
import hashlib
import json
import tomllib
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from edge_asr.adapters.zipformer import ZipformerAdapter
from edge_asr.dataset import load_audio

DATA = Path("data/evaluation/zipformer-e0-20261130-01")
CONFIG = Path("configs/zipformer/b0.toml")
TAPS = {
    "bs": "/Slice_3_output_0",
    "bc": "/downsample_2/ReduceSum_output_0",
    "stem": "/conv/conv.9/Sub_3_output_0",
    "bs_out": "/feed_forward1/out_proj/Add_1_output_0",
    "bc_out": "/feed_forward1/out_proj_8/Add_1_output_0",
}


def row(name, index):
    return json.loads((DATA / f"{name}.jsonl").read_text().splitlines()[index])


def capture(output):
    model = tomllib.loads(CONFIG.read_text())["model"]
    adapter = ZipformerAdapter(model, 16000, Path.cwd())
    adapter.load()
    graph = onnx.load(adapter.model_files["encoder"])
    for name in TAPS.values():
        graph.graph.output.append(
            onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None)
        )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        graph.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    evaluation = [row("pilot", 2), row("pilot", 4), row("endpoint", 4)]
    calibration = [
        row("smoke", 1),
        row("smoke", 2),
        row("pilot", 1),
        row("pilot", 15),
        row("endpoint", 5),
        row("long1", 0),
    ]
    sample_index = {}
    for split, records in [("cal", calibration), ("eval", evaluation)]:
        saved = {key: [] for key in ("x", "cache", *TAPS)}
        rows = []
        for record in records:
            path = Path(record["audio_path"])
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            assert digest == record["audio_sha256"]
            audio = load_audio(path, 16000)
            pcm = np.frombuffer(audio.samples, dtype=np.float32)
            stream = adapter.start_stream()
            # get_frames는 지정 frame 이전을 버린다. 같은 stream에서 앞쪽으로 되돌아가지 않는다.
            states = {
                v.name: np.zeros(
                    [d if isinstance(d, int) else 1 for d in v.shape],
                    np.float32 if v.type == "tensor(float)" else np.int64,
                )
                for v in session.get_inputs()
                if v.name != "x"
            }
            out_names = ["new_" + k for k in states] + list(TAPS.values())
            for start in range(0, len(pcm), 1600):
                adapter.feed(stream, pcm[start : start + 1600])
            nsteps = max(0, (len(pcm) // 160 - 46) // 32 + 1)
            keep = set(np.linspace(0, nsteps - 1, min(48, nsteps), dtype=int))
            for step in range(nsteps):
                x = np.array(stream.get_frames(32 * step, 45), dtype=np.float32).reshape(1, 45, 80)
                values = dict(
                    zip(out_names, session.run(out_names, {"x": x, **states}), strict=True)
                )
                if step in keep:
                    saved["x"].append(x.copy())
                    saved["cache"].append(states["embed_states"])
                    for key, name in TAPS.items():
                        saved[key].append(values[name])
                    rows.append(
                        {
                            "id": record["id"],
                            "wav_sha256": digest,
                            "step": step,
                            "total_steps": nsteps,
                        }
                    )
                states = {k: values["new_" + k] for k in states}
        for key, samples in saved.items():
            np.save(output / f"{split}-{key}.npy", np.stack(samples))
        sample_index[split] = rows
    (output / "samples.json").write_text(json.dumps(sample_index, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    capture(parser.parse_args().output)
