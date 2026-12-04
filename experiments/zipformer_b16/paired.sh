#!/usr/bin/env bash
# 보존 태그의 Python 모듈과 현재 모듈을 같은 Host 자산으로 각각 실행한다.
set -euo pipefail
out=${1:?새 실행 디렉터리}
py=${2:?sherpa-onnx Host Python}
mkdir "$out"
git archive edge-asr-v1.2 src | tar -x -C "$out"
export OPENBLAS_NUM_THREADS=1
ulimit -v 4194304
for arm in v12 candidate; do
  source=src
  if [[ $arm == v12 ]]; then source="$out/src"; fi
  PYTHONPATH="$source:." "$py" -B -c '
from pathlib import Path
from edge_asr.replay import argument_parser, run
a = vars(argument_parser().parse_args())
result = run(Path.cwd(), *(a.pop(k).resolve() for k in ("config","manifest","output","vad_model")), **a)
raise SystemExit(result["status"] != "completed")
' --config configs/zipformer/cpu-efficient-blank025.toml --input-chunk-ms 80 --gap-s 2 \
    --warmup-manifest data/evaluation/zipformer-e0-20261130-01/pilot.jsonl --warmup-max-s 2.5 \
    --manifest results/optimization/zipformer-b5-2-20261201-01/inputs/paced.jsonl \
    --output "$out/paired-$arm-paced" --native-result-on-decode --trace-native \
    --caption-runtime runtimes/zipformer-caption-kiwi-0.25/host --caption-partial 0.28 \
    --compact-caption-log --compact-decoder-log > "$out/paired-$arm-paced.log" 2>&1
done
