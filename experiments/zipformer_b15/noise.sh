#!/usr/bin/env bash
set -euo pipefail
out=${1:?새 결과 디렉터리}
py=${2:?Host sherpa 및 numpy Python}
mkdir "$out"
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1
ulimit -v 4194304
"$py" -Bm experiments.zipformer_b15.noise "$out/inputs"
for suite in pilot onset low-volume silence mixture; do
  for arm in original hp60; do
    "$py" -B scripts/edge_asr.py tools replay-asr --fast --native-result-on-decode \
      --config configs/zipformer/cpu-efficient-blank025.toml --input-chunk-ms 80 --gap-s 2 \
      --warmup-manifest data/evaluation/zipformer-e0-20261130-01/pilot.jsonl --warmup-max-s 2.5 \
      --manifest "$out/inputs/$suite-$arm.jsonl" --output "$out/$suite-$arm" >"$out/$suite-$arm.log" 2>&1
  done
done
