"""RP5 sherpa Fbank과 기존 HAR의 특징 입력 양자화 범위를 비교한다."""

import argparse
import json
from pathlib import Path

import numpy as np

from edge_asr.adapters.zipformer import ZipformerAdapter
from edge_asr.audio_policy import BLOCK_FRAMES, rms_dbfs
from edge_asr.config import load_evaluation_config
from edge_asr.dataset import prepare_track
from edge_asr.qwen.realtime.input_gain import POLICIES, InputGain

# 보존된 quantized.har의 각 input_layer1 input_scale, input_zero_point.
INPUT_QUANT = {
    "h0": (0.08896206319332123, 182),
    "a16body": (0.08896206319332123, 182),
    "h4": (0.08432131260633469, 190),
}
TARGET = "fleurs-14278025439467391857"


def features(adapter, audio, policy):
    stream = adapter.start_stream()
    gain = InputGain(policy) if policy != "off" else None
    for start in range(0, len(audio.samples), BLOCK_FRAMES):
        chunk = audio.samples[start : start + BLOCK_FRAMES]
        adapter.feed(stream, gain.process(chunk) if gain else chunk)
    # 320ms stride와 45프레임 창을 포함하는 B0 입력. 모델 decode는 수행하지 않는다.
    return np.stack(
        [
            np.asarray(stream.get_frames(start, 45), dtype=np.float32).reshape(45, 80)
            for start in range(0, len(audio.samples) // 160 - 45, 32)
        ]
    )


def summary(values):
    result = {
        "values": int(values.size),
        "quantiles_min_p01_p50_p99_max": np.percentile(values, [0, 1, 50, 99, 100]).tolist(),
    }
    result["rounded_outside_uint8"] = {}
    for name, (scale, zero) in INPUT_QUANT.items():
        predicted = np.rint(values / scale + zero)
        result["rounded_outside_uint8"][name] = {
            "under": int(np.count_nonzero(predicted < 0)),
            "over": int(np.count_nonzero(predicted > 255)),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("gain", nargs="+", choices=("off", *POLICIES))
    args = parser.parse_args()
    root = Path.cwd()
    audio, sources, _ = prepare_track(root, args.manifest, gap_s=2)
    adapter = ZipformerAdapter(
        load_evaluation_config(root / "configs/zipformer/b0.toml")["model"], 16000, root
    )
    adapter.load()
    result = {"pcm_sha256": audio.sha256, "quantization": INPUT_QUANT, "policies": {}}
    target = next((source for source in sources if source["id"] == TARGET), None)
    for policy in args.gain:
        values = features(adapter, audio, policy)
        entry = {"track": summary(values)}
        if target:
            frames = target["start"] // 160
            # 첫 2초와 겹치는 45프레임 창. 경계에서는 선행 PCM도 포함한다.
            starts = np.arange(len(values)) * 32
            entry["target_first_2s_overlapping"] = summary(
                values[(starts + 45 > frames) & (starts < frames + 200)]
            )
        result["policies"][policy] = entry
    if target:
        start, end = target["start"], target["end"]
        pcm = np.array(audio.samples[start:end]) * 32768
        result["target_pcm"] = {
            "rms_dbfs": rms_dbfs(audio.samples[start:end]),
            "first_second_rms_dbfs": rms_dbfs(audio.samples[start : start + 16000]),
            "first_nonzero_ms": int(np.flatnonzero(pcm)[0]) / 16,
            "zero_fraction": float(np.mean(pcm == 0)),
            "first_second_abs_le_2_lsb_fraction": float(np.mean(np.abs(pcm[:16000]) <= 2)),
        }
    adapter.close()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
