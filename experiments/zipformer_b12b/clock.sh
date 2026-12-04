#!/usr/bin/env bash
# 동일한 320ms 운영 모델·음원·2스레드로 CPU 상한만 바꾼다.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export B12_OUT=${B12_OUT:?새 결과 경로}
exec 8>results/listener/inference.lock
flock -w 30 8
mkdir "$B12_OUT"
policy=/sys/devices/system/cpu/cpufreq/policy0
trap 'rc=$?; cat "$policy"/scaling_{max_freq,governor} > "$B12_OUT/restored.txt"; printf "%s %d\n" "$(date -Iseconds)" "$rc" > "$B12_OUT/done.txt"' EXIT

disk_errors() {
  sudo -n dmesg --color=never |
    sed -nE '/(I\/O error|EXT4-fs error|nvme.*(timeout|reset|controller is down))/Ip'
}
disk_errors > "$B12_OUT/io-before.txt"
if [[ -s "$B12_OUT/io-before.txt" ]]; then exit 3; fi
git rev-parse HEAD > "$B12_OUT/commit.txt"
cat "$policy"/scaling_{max_freq,governor} > "$B12_OUT/initial.txt"
for cap in 1500000 1800000 2100000 2400000; do
  export B12_CPU_MAX_KHZ="$cap"
  bash experiments/zipformer_b12a/run.sh fast paired 100 "$cap"
  path="$B12_OUT/paired-paced-100-$cap"
  PYTHONPATH=src .venv/bin/python -B experiments/zipformer_b10b/sample_pss.py \
    "$path" "$path.pss.jsonl" --pmic 8>&- &
  observer=$!
  rc=0
  bash experiments/zipformer_b12a/run.sh paced paired 100 "$cap" || rc=$?
  if ((rc)); then
    kill "$observer" 2>/dev/null || true
    wait "$observer" 2>/dev/null || true
    exit "$rc"
  fi
  wait "$observer"
  disk_errors > "$B12_OUT/io-$cap.txt"
  if [[ -s "$B12_OUT/io-$cap.txt" ]]; then exit 3; fi
done
