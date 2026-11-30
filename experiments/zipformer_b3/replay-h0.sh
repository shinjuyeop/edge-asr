#!/usr/bin/env bash
# RP5에서 B4-H0에 고정한 자산을 확인하고 기존 replay-asr를 실행한다.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
assets="$PWD/models/zipformer-b3-20261130-01"
ort="$PWD/.venv/lib/python3.11/site-packages/sherpa_onnx/lib/libonnxruntime.so"
config=configs/zipformer/b4-h0.toml
if ! sha256sum --quiet --check configs/zipformer/b4-h0.sha256; then
    echo "B4-H0: 고정 파일 검증 실패. CPU로 시작하려면 configs/zipformer/b0.toml을 사용하세요." >&2
    exit 1
fi
if [[ ! -c /dev/hailo0 || ! -r /dev/hailo0 || ! -w /dev/hailo0 ]]; then
    echo "B4-H0: /dev/hailo0에 접근할 수 없습니다. CPU로 시작하려면 configs/zipformer/b0.toml을 사용하세요." >&2
    exit 1
fi
if [[ ${1:-} == --check && $# == 1 ]]; then
    exit 0
fi
for arg in "$@"; do
    case "$arg" in
        --config*|--conf|--con|--co|--c)
            echo "B4-H0: 실행 프로필은 $config 파일로 고정되어 있습니다." >&2
            exit 2
            ;;
    esac
done
exec env -u EDGE_ASR_B3_SPLIT_CPU -u EDGE_ASR_B3_MULTIPLE \
    LD_PRELOAD="$assets/libb3-full.so" EDGE_ASR_ORT_LIBRARY="$ort" \
    EDGE_ASR_B3_ASSETS="$assets/fullcal" EDGE_ASR_B4_H0_HEF="$assets/fullcal/a3n.hef" \
    .venv/bin/python scripts/edge_asr.py tools replay-asr --config "$config" "$@"
