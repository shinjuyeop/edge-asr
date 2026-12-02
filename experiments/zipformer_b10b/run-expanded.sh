#!/usr/bin/env bash
# 고속 선별을 통과한 캐시 후보만 L3 개발 CV24와 L2 long5로 확대한다.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
out=${B10_OUT:?별도 결과 경로}
overlay=${1:?L0에 사용한 실험 Python 경로}
mkdir "$out"
exec 8>results/listener/inference.lock
flock -n 8
trap 'rc=$?; printf "%s %s\n" "$(date -Iseconds)" "$rc" > "$out/finished.txt"' EXIT
cool() {
  for attempt in {1..36}; do
    if (( $(cat /sys/class/thermal/thermal_zone0/temp) <= 69500 )); then return; fi
    sleep 5
  done
}
for suite in cv24 long5; do
  for policy in clone move; do
    cool
    mode=0
    [[ $policy != move ]] || mode=1
    PYTHONPATH="$overlay" EDGE_ASR_MOVE_ZIPFORMER_CACHE="$mode" \
      bash experiments/zipformer_b10a/run.sh fast "$suite" "$policy"
  done
done
cool
e0=data/evaluation/zipformer-e0-20261130-01
heap="$out/long5-fast-heap-probe"
mkdir "$out/short"
PYTHONPATH=src B5_OUT="$out" B5_CPU_MAX_KHZ=1500000 \
  bash experiments/zipformer_b5_1/run.sh guarded \
  .venv/bin/python -B scripts/edge_asr.py tools thermal-run --output "$heap" --timeout-s 420 \
  --temperature-policy operational --skip-temperature-admission -- \
  .venv/bin/python -B experiments/zipformer_b10b/heap_probe.py "$out/short/heap.jsonl" \
  scripts/edge_asr.py tools replay-asr --config configs/zipformer/cpu-efficient-blank025.toml \
  --manifest "$e0/long5.jsonl" --output "$heap" --gap-s 0 --fast --trace-native \
  --warmup-manifest "$e0/pilot.jsonl" --warmup-max-s 2.5 > "$heap.launcher.log" 2>&1
