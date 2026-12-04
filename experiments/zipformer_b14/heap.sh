#!/usr/bin/env bash
# 실제 ARM worker의 Python·glibc 할당을 별도로 표본화한다.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
out=${B14_OUT:?new output directory}
e0=data/evaluation/zipformer-e0-20261130-01
py=.venv/bin/python
mkdir "$out"
exec 8>results/listener/inference.lock
flock -w 45 8
policy=/sys/devices/system/cpu/cpufreq/policy0
trap 'rc=$?; cat "$policy"/scaling_{max_freq,governor} > "$out/restored.txt"; printf "%s\n" "$rc" > "$out/exit.txt"' EXIT
git rev-parse HEAD > "$out/source-commit.txt"
PYTHONPATH=src B14_HEAP_RECLAIM=1 B5_OUT="$out" B5_CPU_MAX_KHZ=1500000 \
  bash experiments/zipformer_b5_1/run.sh guarded \
    "$py" -B scripts/edge_asr.py tools thermal-run --output "$out/long5-fast-heap-probe" \
      --timeout-s 420 --temperature-policy operational --skip-temperature-admission -- \
    "$py" -B experiments/zipformer_b10b/heap_probe.py "$out/heap.jsonl" \
      scripts/edge_asr.py tools replay-asr --config configs/zipformer/cpu-efficient-blank025.toml \
      --manifest "$e0/long5.jsonl" --output "$out/long5-fast-heap-probe" --gap-s 0 --fast \
      --warmup-manifest "$e0/pilot.jsonl" --warmup-max-s 2.5 > "$out/heap.launcher.log" 2>&1
