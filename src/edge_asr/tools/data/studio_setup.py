"""새 RP5의 V1.3 모델과 공식 샘플을 준비하고 시작 전 무결성을 확인한다."""

import argparse
import os
import subprocess
import tempfile
import tomllib
from pathlib import Path

from edge_asr.artifacts import digest
from edge_asr.captions.format import load_formatter
from edge_asr.config import load_evaluation_config
from edge_asr.tools.data import official_sample
from edge_asr.tools.data.kss import fetch
from edge_asr.tools.probes.studio import check_packages, check_startup

MODEL = (
    "https://huggingface.co/kangkyu/icefall-asr-ko-streaming-zipformer-174m"
    "/resolve/f0e73b1653c3ea75898c6d949dd71c690c9121da"
)


def ensure_file(path, url, sha256, *, check):
    if path.exists():
        if digest(path) != sha256:
            raise ValueError(f"기존 파일 SHA-256 불일치. 원본을 보존합니다. {path}")
        return
    if check:
        raise FileNotFoundError(f"파일 누락. {path}")
    print(f"다운로드 중 · {path.name}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as temporary:
        data, _ = fetch(url, 160 * 1024**2)
        temporary.write(data)
        temporary.flush()
        if digest(Path(temporary.name)) != sha256:
            raise ValueError(f"다운로드 SHA-256 불일치. {url}")
        # 같은 경로에 다른 파일이 먼저 생기면 교체하지 않는다.
        os.link(temporary.name, path)


def prepare(root, *, check):
    profile = tomllib.loads((root / "configs/listener_quickstart.toml").read_text())
    model = load_evaluation_config(root / profile["config"])["model"]
    frozen = tomllib.loads((root / "configs/zipformer/b8-validation.toml").read_text())
    if digest(root / model["cpu_provider_config"]) != frozen["cpu_options_sha256"]:
        raise ValueError("CPU 설정 SHA-256 불일치")
    hashes = frozen["assets"]
    for name in ("tokens.txt", model["encoder"], model["decoder"], model["joiner"]):
        path = Path(model["path"]) / name
        ensure_file(root / path, f"{MODEL}/{name}", hashes[str(path)], check=check)

    ensure_file(
        root / official_sample.WAV,
        f"{official_sample.SOURCE}/resolve/{official_sample.REVISION}/test_wavs/0.wav",
        official_sample.WAV_SHA256,
        check=check,
    )
    manifest = root / profile["manifest"]
    if check and not manifest.is_file():
        raise FileNotFoundError(f"샘플 목록 누락. {manifest}")
    official_sample.prepare(root, manifest)
    return profile["replay"]["caption_runtime"], frozen["weights_sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="다운로드 없이 검사")
    mode.add_argument("--check-rp5", action="store_true", help="RP5 장비 확인 필수")
    args = parser.parse_args()
    try:
        check_packages(Path.cwd())
        import numpy  # noqa: F401
        import sherpa_onnx  # noqa: F401

        runtime, weights_sha256 = prepare(Path.cwd(), check=args.check or args.check_rp5)
        _, metadata = load_formatter(runtime)
        if metadata["weights_sha256"] != weights_sha256:
            raise ValueError("Kiwi cong.mdl SHA-256 불일치")
        print("Zipformer 모델 4개 · 공식 샘플 · Kiwi 검사 통과")
        if args.check or args.check_rp5:
            check_startup(require_rp5=args.check_rp5)
    except (
        ImportError,
        KeyError,
        OSError,
        ValueError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as error:
        parser.exit(
            1,
            f"Studio 준비 실패 · {error}\n문제 해결 안내 · docs/guides/setup.md\n",
        )


if __name__ == "__main__":
    main()
