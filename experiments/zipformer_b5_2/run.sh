#!/usr/bin/env bash
# 원본 평가기와 B5-1 RP5 가드를 사용하고 모델별 탐색 설정만 파생한다.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export B5_OUT=${B5_OUT:-results/optimization/zipformer-b5-2-20261201-01}
mkdir -p "$B5_OUT/configs"

run() {
  local dataset=$1 backend=$2 beam=$3 penalty=$4 gain=$5 mode=$6 base config
  case "$backend" in
    b0) base=configs/zipformer/b0.toml ;;
    h0|a16body) base=configs/zipformer/b4-h0.toml ;;
    h4) base=models/zipformer-b6a-20261130-01/h4_a3n_ffn1.toml ;;
    *) return 2 ;;
  esac
  case "$beam" in 0|2|4|8) ;; *) return 2 ;; esac
  case "$penalty" in 0|0.1|0.25|0.5) ;; *) return 2 ;; esac
  config="$B5_OUT/configs/$backend-b$beam-p$penalty.toml"
  .venv/bin/python -B - "$base" "$config" "$beam" "$penalty" <<'PY'
import re
import sys
from pathlib import Path

base, dest = map(Path, sys.argv[1:3])
beam, penalty = sys.argv[3:]
text = re.sub(
    r"(?m)^(?:decoding_method|max_active_paths|blank_penalty)\s*=.*\n", "", base.read_text()
)
method = "greedy_search" if beam == "0" else "modified_beam_search"
settings = f'[model]\ndecoding_method = "{method}"\nblank_penalty = {float(penalty)}'
if beam != "0":
    settings += f"\nmax_active_paths = {beam}"
text = text.replace("[model]", settings, 1)
if dest.exists():
    if dest.read_text() != text:
        raise RuntimeError(f"설정이 기존 실행과 다릅니다. {dest}")
else:
    with dest.open("x") as output:
        output.write(text)
PY
  B5_CONFIG="$config" B5_RUN_SUFFIX="-b$beam-p$penalty${B5_TAG:+-$B5_TAG}" \
    bash experiments/zipformer_b5_1/run.sh compare "$dataset" "$backend" "$gain" "$mode"
}

case "${1:?screen 또는 compare}" in
  screen)
    for dataset in onset silence smoke endpoint; do run "$dataset" b0 0 0.1 off fast; done
    run low-volume b0 0 0.1 off fast
    for dataset in onset silence smoke endpoint; do run "$dataset" b0 0 0.5 off fast; done
    run low-volume b0 0 0.5 off fast
    for dataset in smoke endpoint; do run "$dataset" b0 0 0.25 off fast; done
    ;;
  compare)
    shift
    run "$@"
    ;;
  *) exit 2 ;;
esac
