"""새 RP5의 V1.3 모델과 공식 샘플을 준비하고 시작 전 무결성을 확인한다."""

import argparse
import os
import tempfile
import tomllib
from pathlib import Path

from edge_asr.artifacts import digest
from edge_asr.captions.format import load_formatter
from edge_asr.config import load_evaluation_config
from edge_asr.tools.data import official_sample
from edge_asr.tools.data.kss import fetch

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
    parser.add_argument("--check", action="store_true", help="다운로드 없이 검사")
    args = parser.parse_args()
    try:
        import numpy  # noqa: F401
        import sherpa_onnx  # noqa: F401

        runtime, weights_sha256 = prepare(Path.cwd(), check=args.check)
        _, metadata = load_formatter(runtime)
        if metadata["weights_sha256"] != weights_sha256:
            raise ValueError("Kiwi cong.mdl SHA-256 불일치")
    except (ImportError, KeyError, OSError, ValueError, RuntimeError) as error:
        parser.exit(
            1,
            f"Studio 준비 실패 · {error}\n설치 안내를 확인하고 bash install.sh를 다시 실행하세요.\n",
        )
    print("Zipformer 모델 4개 · 공식 샘플 · Kiwi 검사 통과")


if __name__ == "__main__":
    main()
