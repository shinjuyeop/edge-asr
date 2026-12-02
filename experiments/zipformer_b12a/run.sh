#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
out=${B12_OUT:?새 결과 경로}
kind=${1:?fast 또는 paced}
suite=${2:?평가 자료}
period=${3:?PCM 공급 간격}
tag=${4:?실행 ID}
config=${B12_CONFIG:-configs/zipformer/cpu-efficient-blank025.toml}
e0=data/evaluation/zipformer-e0-20261130-01
py=.venv/bin/python
gap=2
case "$suite" in
  smoke|pilot|low-volume|silence|endpoint|natural-extra|seoul8|reading4|fixed100|cv24) manifest=$e0/$suite.jsonl ;;
  paired) manifest=results/optimization/zipformer-b5-2-20261201-01/inputs/paced.jsonl ;;
  onset) manifest=results/optimization/zipformer-b6a-20261130-01/onset-audit.jsonl ;;
  long1|long5|stress) manifest=$e0/$suite.jsonl; gap=0 ;;
  *) exit 2 ;;
esac
case "$tag" in *[!a-zA-Z0-9_-]*) exit 2 ;; esac
case "$period" in 10|20|40|80|100) ;; *) exit 2 ;; esac
mkdir -p "$out"
path="$out/$suite-$kind-$period-$tag"
if [[ -e "$path" || -e "$path.launcher.log" ]]; then exit 1; fi
cmd=("$py" -B scripts/edge_asr.py tools replay-asr --config "$config" --output "$path"
  --manifest "$manifest" --gap-s "$gap" --input-chunk-ms "$period" --trace-native
  --warmup-manifest "$e0/pilot.jsonl" --warmup-max-s 2.5)
case "$kind" in
  fast) cmd+=(--fast) ;;
  paced) cmd+=(--caption-runtime runtimes/zipformer-caption-kiwi-0.25/python
    --caption-partial 0.5 --compact-caption-log) ;;
  *) exit 2 ;;
esac
printf '%s %s\n' "$(date -Iseconds)" "$path"
B5_OUT="$out" B5_CPU_MAX_KHZ=1500000 bash experiments/zipformer_b5_1/run.sh guarded \
  "$py" -B scripts/edge_asr.py tools thermal-run --output "$path" --timeout-s 2100 \
  --temperature-policy operational --skip-temperature-admission -- "${cmd[@]}" \
  > "$path.launcher.log" 2>&1
