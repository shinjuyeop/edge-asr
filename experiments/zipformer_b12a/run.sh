#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
out=${B12_OUT:?새 결과 경로}
kind=${1:?fast, paced 또는 profile}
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
  independent) manifest=${B12_INDEPENDENT_MANIFEST:?동결한 독립 평가 목록} ;;
  onset) manifest=results/optimization/zipformer-b6a-20261130-01/onset-audit.jsonl ;;
  long1|long5|stress) manifest=$e0/$suite.jsonl; gap=0 ;;
  *) exit 2 ;;
esac
case "$tag" in *[!a-zA-Z0-9_-]*) exit 2 ;; esac
case "$period" in 10|20|40|80|100) ;; *) exit 2 ;; esac
mkdir -p "$out"
path="$out/$suite-$kind-$period-$tag"
if [[ -e "$path" || -e "$path.launcher.log" ]]; then exit 1; fi
cmd=("$py" -B scripts/edge_asr.py tools)
common=(--config "$config" --output "$path" --manifest "$manifest" --gap-s "$gap"
  --input-chunk-ms "$period")
case "$kind" in
  profile)
    cmd+=(profile-zipformer "${common[@]}" --warmup-s 2.5 --seconds "${5:?프로파일 원음 길이}")
    if [[ ${B12_TRACE:-plain} == ort || ${B12_TRACE:-plain} == nodes ]]; then
      hook=$PWD/runtimes/asr-comparison-20261127-01/ort-profile/libedge_asr_ort_trace.so
      ort=$PWD/.venv/lib/python3.11/site-packages/sherpa_onnx/lib/libonnxruntime.so
      cmd=(env "LD_PRELOAD=$hook" "EDGE_ASR_ORT_LIBRARY=$ort" "${cmd[@]}" --ort-hook "$hook")
      if [[ $B12_TRACE == nodes ]]; then
        cmd=(env "EDGE_ASR_ORT_NODE_PROFILE_PREFIX=$(realpath -m "$path")/node" "${cmd[@]}")
      fi
    fi
    ;;
  fast|paced)
    cmd+=(replay-asr "${common[@]}"
      --warmup-manifest "$e0/pilot.jsonl" --warmup-max-s 2.5)
    if [[ ${B12_TRACE_NATIVE:-1} == 1 ]]; then cmd+=(--trace-native); fi
    if [[ ${B12_RESULT_ON_DECODE:-0} == 1 ]]; then cmd+=(--native-result-on-decode); fi
    if [[ ${B12_TRACE_STAGES:-0} == 1 ]]; then cmd+=(--trace-transducer-stages); fi
    if [[ -n ${B12_INPUT_GAIN:-} ]]; then cmd+=(--input-gain "$B12_INPUT_GAIN"); fi
    if [[ $kind == fast ]]; then
      cmd+=(--fast)
    else
      cmd+=(--caption-runtime runtimes/zipformer-caption-kiwi-0.25/python
        --caption-partial "${B12_CAPTION_PARTIAL:-0.5}" --compact-caption-log)
      if [[ ${B12_COMPACT_DECODER_LOG:-0} == 1 ]]; then cmd+=(--compact-decoder-log); fi
    fi
    ;;
  *) exit 2 ;;
esac
if [[ -n ${B12_ARENA_MAX:-} ]]; then cmd=(env "MALLOC_ARENA_MAX=$B12_ARENA_MAX" "${cmd[@]}"); fi
printf '%s %s\n' "$(date -Iseconds)" "$path"
B5_OUT="$out" B5_CPU_MAX_KHZ="${B12_CPU_MAX_KHZ:-1500000}" bash experiments/zipformer_b5_1/run.sh guarded \
  "$py" -B scripts/edge_asr.py tools thermal-run --output "$path" --timeout-s 2100 \
  --temperature-policy operational --skip-temperature-admission -- "${cmd[@]}" \
  > "$path.launcher.log" 2>&1
