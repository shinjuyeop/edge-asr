#!/usr/bin/env bash
# 동일한 주석 PCM을 1.5GHz로 공급하고 외부에서 PSS를 표본화한다.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export B12_OUT=${B12_OUT:?새 결과 경로}
export B12_CPU_MAX_KHZ=1500000
config=${1:?모델 설정}
tag=${2:?실행 ID}
export B12_INPUT_GAIN=${3:-}
exec 8>results/listener/inference.lock
flock -w 30 8
mkdir -p "$B12_OUT"
path="$B12_OUT/paired-paced-100-$tag"
if [[ -e "$path" || -e "$path.pss.jsonl" ]]; then exit 1; fi
if [[ $tag == *[!a-zA-Z0-9_-]* ]]; then exit 2; fi
PYTHONPATH=src .venv/bin/python -B experiments/zipformer_b10b/sample_pss.py \
  "$path" "$path.pss.jsonl" 8>&- &
observer=$!
rc=0
B12_CONFIG="$config" bash experiments/zipformer_b12a/run.sh paced paired 100 "$tag" || rc=$?
if ((rc)); then
  kill "$observer" 2>/dev/null || true
  wait "$observer" 2>/dev/null || true
  exit "$rc"
fi
wait "$observer"
cat /sys/devices/system/cpu/cpufreq/policy0/scaling_{max_freq,governor} > "$B12_OUT/$tag.restored.txt"
