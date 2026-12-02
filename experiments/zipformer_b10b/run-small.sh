#!/usr/bin/env bash
# S0/S1 30분 대조가 끝난 뒤 단독으로 실행한다.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
out=${B10_OUT:?별도 결과 경로}
assets=${1:?빌드 자산 디렉터리}
runner=experiments/zipformer_b10a/run.sh
overlay="$out/overlay-arm"
root=$PWD
exec 8>results/listener/inference.lock
flock -n 8
py=.venv/bin/python
mkdir -p "$out/short" "$out/matmul"
.venv/bin/python -B experiments/zipformer_b10b/overlay.py \
  .venv/lib/python3.11/site-packages/sherpa_onnx "$assets/extension.so" "$overlay"
PYTHONPATH="$root/$overlay" "$py" -B -c \
  'import sherpa_onnx as s; assert s.version == "2.0.1" and s.onnxruntime_version == "1.28.2"; print(s.__file__, s.git_sha1)'
{
  printf '%s\n' "$overlay"
  sha256sum "$assets"/extension.so "$assets"/matmul-bench "$assets"/matmul-probes/*.onnx \
    .venv/lib/python3.11/site-packages/sherpa_onnx/lib/libonnxruntime.so
  git rev-parse HEAD
  uname -a
} > "$out/short/binary-identity.txt"
cool() {
  for attempt in {1..36}; do
    if (( $(cat /sys/class/thermal/thermal_zone0/temp) <= 69500 )); then return; fi
    sleep 5
  done
}
arm() {
  local policy=$1; shift
  if [[ $policy == official ]]; then
    bash "$runner" "$@"
    return
  fi
  local move=0
  [[ $policy != move ]] || move=1
  PYTHONPATH="$root/$overlay" EDGE_ASR_MOVE_ZIPFORMER_CACHE="$move" bash "$runner" "$@"
}
cool
arm official fast smoke official
arm clone fast smoke clone
arm move fast smoke move
PYTHONPATH=src "$py" -B - "$out" <<'PY'
from pathlib import Path
import sys
from edge_asr.tools.reports.stream_parity import compare
base=Path(sys.argv[1])
for arm in ("clone", "move"):
    value=compare([base/"smoke-fast-official",base/f"smoke-fast-{arm}"])
    for key in ("config", "model_files", "audio", "events", "segments", "finished"):
        if not value["checks"][key]:
            raise ValueError((arm, key, value))
    if value["native_tokens"] is not True:
        raise ValueError((arm,value))
PY
for seconds in 1 3 5; do
  cool
  arm clone profile long1 "clone-${seconds}s-a" "$seconds"
  arm move profile long1 "move-${seconds}s-a" "$seconds"
  arm move profile long1 "move-${seconds}s-b" "$seconds"
  arm clone profile long1 "clone-${seconds}s-b" "$seconds"
done
cool
for policy in clone move; do
  EDGE_ASR_ZIPFORMER_CACHE_TRACE="$root/$out/short/$policy-cache.csv" \
    B10_TRACE=ort arm "$policy" profile long1 "$policy-5s-trace" 5
done
for suite in pilot endpoint; do
  cool; arm clone fast "$suite" clone
  cool; arm move fast "$suite" move
done
cool; arm clone paced paired clone
cool; arm move paced paired move
# 다음 두 실행에는 배포 라이브러리를 사용하며 띄어쓰기 정책은 동일하다.
cool; B10_DISPLAY=0.5 arm official paced long1 full-display-log
cool; B10_DISPLAY=0.5 B10_COMPACT_CAPTIONS=1 arm official paced long1 compact-display-log
cool
ort=.venv/lib/python3.11/site-packages/sherpa_onnx/lib/libonnxruntime.so
B5_OUT="$out" B5_CPU_MAX_KHZ=1500000 bash experiments/zipformer_b5_1/run.sh guarded \
  bash -s -- "$assets" "$ort" "$out" <<'BENCH'
set -euo pipefail
assets=$1 ort=$2 out=$3
vcgencmd measure_temp > "$out/matmul/before.txt"
for model in "$assets"/matmul-probes/*.onnx; do
  name=$(basename "$model" .onnx)
  for shape in 1:1 2:1 2:0; do
    IFS=: read -r threads prepack <<<"$shape"
    "$assets/matmul-bench" "$ort" "$model" "$threads" "$prepack" \
      > "$out/matmul/$name-t$threads-p$prepack.json"
  done
done
vcgencmd measure_temp > "$out/matmul/after.txt"
BENCH
cool
# Tracemalloc의 실행 시간은 상대 성능에 사용하지 않는다.
e0=data/evaluation/zipformer-e0-20261130-01
heap="$out/long5-fast-heap-probe"
test ! -e "$heap"
PYTHONPATH=src B5_OUT="$out" B5_CPU_MAX_KHZ=1500000 \
  bash experiments/zipformer_b5_1/run.sh guarded \
  "$py" -B scripts/edge_asr.py tools thermal-run --output "$heap" --timeout-s 420 \
  --temperature-policy operational -- \
  "$py" -B experiments/zipformer_b10b/heap_probe.py "$out/short/heap.jsonl" scripts/edge_asr.py \
  tools replay-asr --config configs/zipformer/cpu-efficient-blank025.toml \
  --manifest "$e0/long5.jsonl" --output "$heap" --gap-s 0 --fast --trace-native \
  --warmup-manifest "$e0/pilot.jsonl" --warmup-max-s 2.5 > "$heap.launcher.log" 2>&1
