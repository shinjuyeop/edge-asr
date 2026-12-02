#!/usr/bin/env bash
# 새 자산은 SHA-256을 검증한 뒤 기존 평가기로 실행한다.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export B12_OUT=${B12_OUT:?새 결과 경로}
asset_root=models/zipformer-b12a-20261202-01
mkdir "$B12_OUT"
exec 8>results/listener/inference.lock
flock -n 8
trap 'rc=$?; cat /sys/devices/system/cpu/cpufreq/policy0/scaling_{max_freq,governor} > "$B12_OUT/restored.txt"; printf "%s %d\n" "$(date -Iseconds)" "$rc" > "$B12_OUT/done.txt"' EXIT
git rev-parse HEAD > "$B12_OUT/commit.txt"
(cd "$asset_root" && sha256sum -c SHA256SUMS) > "$B12_OUT/assets-verified.txt"

scenario() {
  local mode=$1 suite=$2 variant=$3 period=${4:-100}
  local profile
  case "$variant" in
    stock|feed20) profile=configs/zipformer/cpu-efficient-blank025.toml ;;
    r320i8) profile=configs/zipformer/b12a-reexport-320-int8.toml ;;
    r320fp) profile=configs/zipformer/b12a-reexport-320-fp32.toml ;;
    n160|n160feed20) profile=configs/zipformer/b12a-native-160-int8.toml ;;
    *) exit 2 ;;
  esac
  local tag="$variant${5:-}${6:-}"
  B12_CONFIG="$profile" bash experiments/zipformer_b12a/run.sh "$mode" "$suite" "$period" "$tag" "${5:-}"
}

for suite in smoke pilot; do
  for variant in stock r320fp r320i8 n160; do scenario fast "$suite" "$variant"; done
done
for suite in low-volume onset silence endpoint; do
  scenario fast "$suite" stock
  scenario fast "$suite" n160
  scenario fast "$suite" feed20 20
done
for variant in stock n160; do
  for seconds in 1 3 5; do
    # Role profile is a separate observation after the uninstrumented high-speed full tracks.
    scenario profile long1 "$variant" 100 "$seconds" plain
    B12_TRACE=ort scenario profile long1 "$variant" 100 "$seconds"
  done
done
# Measure the native shift in isolation with the same 100ms paced input.
scenario paced paired stock
scenario paced paired n160
