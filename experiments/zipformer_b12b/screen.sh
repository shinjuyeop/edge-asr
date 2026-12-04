#!/usr/bin/env bash
# 1.5GHz 초기 선별. 같은 174M 재수출 Encoder 비교에서 Predictor와 Joiner를 고정한다.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export B12_OUT=${B12_OUT:?새 결과 경로}
export B12_CPU_MAX_KHZ=1500000
group=${1:?models 또는 decoder}
exec 8>results/listener/inference.lock
flock -w 30 8
mkdir -p "$B12_OUT"
status="$B12_OUT/$group"
mkdir "$status"
trap 'rc=$?; cat /sys/devices/system/cpu/cpufreq/policy0/scaling_{max_freq,governor} > "$status/restored.txt"; printf "%s %d\n" "$(date -Iseconds)" "$rc" > "$status/done.txt"' EXIT

check_disk() {
  sudo -n dmesg --color=never |
    sed -nE '/(I\/O error|EXT4-fs error|nvme.*(timeout|reset|controller is down))/Ip' > "$status/io.txt"
  if [[ -s "$status/io.txt" ]]; then exit 3; fi
}
fast() {
  B12_CONFIG="$1" B12_INPUT_GAIN="${4:-}" bash experiments/zipformer_b12a/run.sh fast "$2" 100 "$3"
  check_disk
}

git rev-parse HEAD > "$status/commit.txt"
check_disk
case "$group" in
  models)
    for suite in smoke pilot; do
      fast configs/model_comparison/zipformer_72m.toml "$suite" m72-640
      fast configs/zipformer/b12b-72m-320ms.toml "$suite" m72-320
      fast configs/zipformer/b12b-72m-160ms.toml "$suite" m72-160
    done
    fast configs/model_comparison/nemotron_160ms.toml smoke nemotron160
    for suite in onset low-volume silence; do
      fast configs/zipformer/b12b-72m-320ms.toml "$suite" m72-320
      fast configs/zipformer/b12b-72m-160ms.toml "$suite" m72-160
    done
    ;;
  decoder)
    base=configs/zipformer/b12a-native-160-int8.toml
    mkdir "$status/configs"
    control="$status/configs/m174-320.toml"
    sed 's|models/zipformer-b12a-20261202-01/export-160|models/zipformer-b12b-20261204-01/174m-320|' "$base" > "$control"
    for spec in 0 0.5; do
      sed "s/blank_penalty = 0.25/blank_penalty = $spec/" "$base" > "$status/configs/p$spec.toml"
    done
    sed '/^decoding_method = /c\decoding_method = "modified_beam_search"\nmax_active_paths = 4' "$base" > "$status/configs/beam4.toml"
    for suite in onset low-volume silence; do
      fast "$control" "$suite" m174-320
      fast "$base" "$suite" m174-160
      fast "$status/configs/p0.toml" "$suite" m174-160-p0
      fast "$status/configs/p0.5.toml" "$suite" m174-160-p05
      fast "$status/configs/beam4.toml" "$suite" m174-160-beam4
      fast "$base" "$suite" m174-160-fixed12 fixed12
    done
    fast "$control" pilot m174-320
    ;;
  *) exit 2 ;;
esac
