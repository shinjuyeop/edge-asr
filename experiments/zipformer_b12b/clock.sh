#!/usr/bin/env bash
# 동일한 320ms 운영 모델·음원·2스레드로 CPU 상한만 바꾼다.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export B12_OUT=${B12_OUT:?새 결과 경로}
mkdir "$B12_OUT"
exec 8>results/listener/inference.lock
flock -n 8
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
  bash experiments/zipformer_b12a/run.sh paced paired 100 "$cap"
  disk_errors > "$B12_OUT/io-$cap.txt"
  if [[ -s "$B12_OUT/io-$cap.txt" ]]; then exit 3; fi
done
