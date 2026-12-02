#!/usr/bin/env bash
# 같은 30분 PCM의 V1.1 및 80ms 공급을 비교한다.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export B12_OUT=${B12_OUT:?새 결과 경로}
mkdir "$B12_OUT"
exec 8>results/listener/inference.lock
flock -n 8
trap 'rc=$?; cat /sys/devices/system/cpu/cpufreq/policy0/scaling_{max_freq,governor} > "$B12_OUT/restored.txt"; printf "%s %d\n" "$(date -Iseconds)" "$rc" > "$B12_OUT/done.txt"' EXIT
git rev-parse HEAD > "$B12_OUT/commit.txt"

zone=/sys/class/thermal/thermal_zone0/temp
cool_to() {
  local target=$1
  for ((i=0; i<60; i++)); do
    if (( $(cat "$zone") <= target )); then break; fi
    sleep 5
  done
  printf '%s %s %s\n' "$(date -Iseconds)" "$target" "$(cat "$zone")" >> "$B12_OUT/admission.txt"
}
cool_to 66000
first_temperature=$(cat "$zone")
for period in 100 80; do
  if ((period == 80)); then cool_to "$((first_temperature + 1000))"; fi
  out="$B12_OUT/stress-paced-$period-supply"
  PYTHONPATH=src .venv/bin/python -B experiments/zipformer_b10b/sample_pss.py \
    "$out" "$out.pss.jsonl" --system-cpu 8>&- &
  sampler=$!
  rc=0
  B12_TRACE_NATIVE=0 bash experiments/zipformer_b12a/run.sh paced stress "$period" supply || rc=$?
  if ((rc)); then
    kill "$sampler" 2>/dev/null || true
    wait "$sampler" 2>/dev/null || true
    exit "$rc"
  fi
  wait "$sampler"
done
