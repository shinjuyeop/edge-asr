#!/usr/bin/env bash
# Separate samples from the non-instrumented latency trials.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
out=${B10_OUT:?새 실측 경로}
tool=${1:?ARM perf 패키지의 usr 디렉터리}
config=${2:-configs/zipformer/cpu-efficient-blank025.toml}
shim=${3:-}
mkdir "$out"
exec 8>results/listener/inference.lock
flock -n 8
trap 'rc=$?; printf "%s %s\n" "$(date -Iseconds)" "$rc" > "$out/finished.txt"' EXIT
perf="$tool/bin/perf"
library="$tool/lib/aarch64-linux-gnu"
py=.venv/bin/python
command=("$py" -B scripts/edge_asr.py tools profile-zipformer)
if [[ -n $shim ]]; then
  ort=$PWD/.venv/lib/python3.11/site-packages/sherpa_onnx/lib/libonnxruntime.so
  command=(env "EDGE_ASR_ORT_LIBRARY=$ort" "LD_PRELOAD=$shim" "${command[@]}")
fi
export B5_OUT=$out B5_CPU_MAX_KHZ=1500000
for mode in stat record; do
  path="$out/$mode"
  if [[ $mode == stat ]]; then
    args=(stat -x, -o "$out/counters.csv" -e task-clock,context-switches,cycles:u,instructions:u,l1d_cache_refill:u,l2d_cache_refill:u,mem_access:u,stall_backend:u)
  else
    args=(record -e cycles:u -F 499 -o "$out/cycles.data")
  fi
  bash experiments/zipformer_b5_1/run.sh guarded "$py" -B scripts/edge_asr.py tools thermal-run \
    --output "$path" --timeout-s 120 --temperature-policy operational --skip-temperature-admission \
    -- env "LD_LIBRARY_PATH=$library" "$perf" "${args[@]}" "${command[@]}" \
    --config "$config" --output "$path" --seconds 24 --warmup-s 2.5 \
    --manifest data/evaluation/zipformer-e0-20261130-01/long1.jsonl > "$out/$mode-launch.log" 2>&1
done
env "LD_LIBRARY_PATH=$library" "$perf" report -i "$out/cycles.data" --stdio -n --percent-limit 0.1 \
  --sort dso,symbol --no-children > "$out/symbols.txt"
