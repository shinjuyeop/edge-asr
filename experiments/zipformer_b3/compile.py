"""고정 NCHW FP32 그래프를 실제 NHWC 스트리밍 표본으로 Hailo-8L에 컴파일한다."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from hailo_sdk_client import ClientRunner


def compile_partition(directory, name, reuse_har, calibration_limit=None):
    calibration = np.load(
        directory / ("cal-" + {"bs": "bs", "bc": "bc"}.get(name[:2], "x") + ".npy")
    )
    if name.startswith("b"):
        calibration = calibration.reshape(len(calibration), -1, 1, calibration.shape[-1])
    else:
        calibration = calibration.reshape(-1, 45, 80, 1)
    if reuse_har:
        runner = ClientRunner(har=str(reuse_har), hw_arch="hailo8l")
    else:
        runner = ClientRunner(hw_arch="hailo8l")
        runner.translate_onnx_model(str(directory / (name + ".onnx")), name)
        runner.save_har("parsed.har")
    count = len(calibration) if calibration_limit is None else calibration_limit
    if not 1 <= count <= len(calibration):
        raise ValueError("보정 개수는 수집한 표본 범위여야 합니다.")
    runner.load_model_script(
        "model_optimization_flavor(optimization_level=0, compression_level=0)\n"
        f"model_optimization_config(calibration, calibset_size={count})"
    )
    dataset = np.ascontiguousarray(calibration)
    if name in ("a3p", "a3n"):
        inputs = {
            k: v for k, v in runner.get_hn_dict()["layers"].items() if v["type"] == "input_layer"
        }
        cache = np.load(directory / "cal-cache.npy")[:, 0].transpose(0, 2, 3, 1).copy()
        dataset = {
            k: (cache if v["output_shapes"][0][-1] == 128 else calibration)
            for k, v in inputs.items()
        }
        assert len(dataset) == 2
    runner.optimize(dataset)
    runner.save_har("quantized.har")
    binary = runner.compile()
    (directory / (name + ".hef")).write_bytes(binary)
    print("HEF", name, len(binary), hashlib.sha256(binary).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("name")
    cli.add_argument("--reuse-har", type=Path)
    cli.add_argument("--calibration-limit", type=int)
    args = cli.parse_args()
    compile_partition(args.directory.resolve(), args.name, args.reuse_har, args.calibration_limit)
