#!/usr/bin/env bash
# 같은 PCM을 1배속으로 공급해 확정 전용과 실시간 띄어쓰기를 대조한다.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
out=${B10_OUT:?별도 결과 경로}
mkdir -p "$out" results/listener
mkdir "$out/sustained"
exec 8>results/listener/inference.lock
flock -n 8
therm=/sys/class/thermal/thermal_zone0/temp
git rev-parse HEAD > "$out/sustained/source-commit.txt"
sha256sum configs/zipformer/cpu-efficient-blank025.toml \
  data/evaluation/zipformer-e0-20261130-01/{pilot,stress}.jsonl > "$out/sustained/input-config.SHA256SUMS"
run_arm() {
  local tag=$1 display=$2 path="$out/stress-paced-$1" observer rc=0
  printf '%s %s %s\n' "$(date -Iseconds)" "$tag" "$(cat "$therm")" | tee -a "$out/sustained/admission.txt"
  PYTHONPATH=src .venv/bin/python -B experiments/zipformer_b10b/sample_pss.py \
    "$path" "$out/sustained/$tag-pss.jsonl" &
  observer=$!
  B10_OUT="$out" B10_DISPLAY="$display" B10_COMPACT_CAPTIONS=0 \
    bash experiments/zipformer_b10a/run.sh paced stress "$tag" || rc=$?
  if (( rc != 0 )); then kill "$observer" 2>/dev/null || true; fi
  wait "$observer" || true
  return "$rc"
}
initial=$(cat "$therm")
run_arm s0 final
for attempt in {1..60}; do
  if (( $(cat "$therm") <= initial + 1000 )); then break; fi
  sleep 15
done
run_arm s1 0.5
