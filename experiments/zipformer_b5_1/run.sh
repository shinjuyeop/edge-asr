#!/usr/bin/env bash
# Ongoing streams use the same input order, 2 s gap and a separate warmup clip.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
mode=${1:?screen or compare <dataset> <backend> <gain|off> <fast|paced>}
out=${B5_OUT:-results/optimization/zipformer-b5-1-20261201-01}
e0=data/evaluation/zipformer-e0-20261130-01
b3=$PWD/models/zipformer-b3-20261130-01
b6=$PWD/models/zipformer-b6a-20261130-01
onset=results/optimization/zipformer-b6a-20261130-01/onset-audit.jsonl
freq=/sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq
governor=/sys/devices/system/cpu/cpufreq/policy0/scaling_governor
mkdir -p "$out"
# 터미널 세션이 끊겨도 동시에 실행되는 두 B5-1 시험이 같은 클럭 가드를 변경하지 않는다.
exec 9>"${XDG_RUNTIME_DIR:-/tmp}/edge-asr-b5-1-rp5-$(id -u).lock"
flock -n 9
old_freq=$(cat "$freq")
old_governor=$(cat "$governor")
restore() {
  echo "$old_freq" | sudo -n tee "$freq" >/dev/null
  if [[ $(cat "$governor") != "$old_governor" ]]; then
    echo "$old_governor" | sudo -n tee "$governor" >/dev/null
  fi
  printf 'restored %s %s\n' "$(cat "$freq")" "$(cat "$governor")"
}
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
case "${B5_CPU_MAX_KHZ:-1500000}" in 800000|900000|1000000|1100000|1200000|1500000|1800000|2100000|2400000) ;; *) exit 2 ;; esac
if ! tr ' ' '\n' < "${freq%/*}/scaling_available_frequencies" | grep -Fxq "${B5_CPU_MAX_KHZ:-1500000}"; then
  printf '지원하지 않는 RP5 CPU 상한입니다.\n' >&2
  exit 2
fi
echo "${B5_CPU_MAX_KHZ:-1500000}" | sudo -n tee "$freq" >/dev/null
if [[ $mode == guarded ]]; then
  shift
  "$@"
  exit
fi
py=.venv/bin/python
if [[ ! -f "$out/solo.jsonl" ]]; then
  "$py" -B - "$onset" "$out/solo.jsonl" <<'PY'
import json
import sys
from pathlib import Path

source, dest = map(Path, sys.argv[1:])
row = next(
    line for line in source.read_text().splitlines()
    if json.loads(line)["id"] == "fleurs-14278025439467391857"
)
with dest.open("x") as output:
    output.write(row + "\n")
PY
fi

run() {
  local dataset=$1 backend=$2 gain=$3 pacing=$4 manifest config
  local path="$out/$dataset-$backend-$gain-$pacing${B5_RUN_SUFFIX:-}"
  local -a environment=() flags=() affinity=()
  local ort
  case "$dataset" in
    onset) manifest=$onset ;;
    onset-prefix)
      manifest=$out/onset-prefix.jsonl
      if [[ ! -f "$manifest" ]]; then
        "$py" -B - "$onset" "$manifest" <<'PYTHON'
import json
import sys
from pathlib import Path

source, dest = map(Path, sys.argv[1:])
rows = source.read_text().splitlines()[:3]
if len(rows) != 3 or json.loads(rows[-1])["id"] != "fleurs-14278025439467391857":
    raise ValueError("문두 누락을 재현한 선행 원음과 대상의 순서가 다릅니다.")
with dest.open("x") as output:
    output.write("\n".join(rows) + "\n")
PYTHON
      fi
      ;;
    solo) manifest=$out/solo.jsonl ;;
    custom) manifest=${B5_MANIFEST:?custom에는 입력 manifest 필요} ;;
    smoke|low-volume|silence|pilot|seoul8|natural-extra|endpoint|fixed100|reading4|cv24|cv36|long1|long5) manifest=$e0/$dataset.jsonl ;;
    *) return 2 ;;
  esac
  case "$backend" in
    b0) config=configs/zipformer/b0.toml ;;
    b0blank)
      [[ $gain == off ]] || return 2
      config=experiments/zipformer_b5_1/b0-blank025.toml
      ;;
    h0|a16body)
      config=configs/zipformer/b4-h0.toml
      ort=$("$py" -c 'import pathlib,sherpa_onnx; print(next(pathlib.Path(sherpa_onnx.__file__).parent.rglob("libonnxruntime.so*")))')
      local assets=$b3/fullcal
      if [[ $backend == a16body ]]; then assets=$b6/dir-a3n-a16body; fi
      environment=(LD_PRELOAD="$b3/libb3-full.so" EDGE_ASR_ORT_LIBRARY="$ort"
                   EDGE_ASR_B3_ASSETS="$assets" EDGE_ASR_B4_H0_HEF="$assets/a3n.hef")
      ;;
    h4)
      config=$b6/h4_a3n_ffn1.toml
      ort=$("$py" -c 'import pathlib,sherpa_onnx; print(next(pathlib.Path(sherpa_onnx.__file__).parent.rglob("libonnxruntime.so*")))')
      environment=(LD_PRELOAD="$b6/libb6a.so" EDGE_ASR_ORT_LIBRARY="$ort" EDGE_ASR_B6A_ASSETS="$b6")
      ;;
    *) return 2 ;;
  esac
  config=${B5_CONFIG:-$config}
  if [[ -n ${B5_CPU_LIST:-} ]]; then
    affinity=(taskset -c "$B5_CPU_LIST")
  fi
  case "$pacing" in
    fast) flags+=(--fast --trace-native) ;;
    paced) flags+=(--trace-native) ;;
    *) return 2 ;;
  esac
  if [[ $gain != off ]]; then
    flags+=(--input-gain "$gain")
    if [[ $dataset == onset* || $dataset == solo ]]; then flags+=(--trace-input-gain); fi
  fi
  if [[ -e $path || -e $path.launcher.log ]]; then
    printf '기존 실행과 시작 로그를 보존합니다. %s\n' "$path" >&2
    return 1
  fi
  printf '%s %s\n' "$(date -Iseconds)" "$path"
  "$py" -B scripts/edge_asr.py tools thermal-run --output "$path" --timeout-s 1200 \
    --temperature-policy operational --skip-temperature-admission -- \
    env "${environment[@]}" "${affinity[@]}" "$py" -B scripts/edge_asr.py tools replay-asr \
      --config "$config" --manifest "$manifest" --output "$path" --gap-s "${B5_GAP:-2}" \
      --warmup-manifest "$e0/pilot.jsonl" --warmup-max-s 2.5 "${flags[@]}" \
      >"$path.launcher.log" 2>&1
}
case "$mode" in
  screen)
    for gain in off fixed12 rms24; do
      for dataset in onset smoke silence low-volume; do
        run "$dataset" b0 "$gain" fast
      done
    done
    for gain in off fixed12 rms24; do run solo b0 "$gain" fast; done
    ;;
  compare)
    shift
    run "$@"
    ;;
  *) exit 2 ;;
esac
