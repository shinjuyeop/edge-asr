#!/usr/bin/env bash
# 같은 워밍업·PCM·열 가드로 ONNX와 자막 정책을 따로 대조한다.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
out=${B10_OUT:-results/optimization/zipformer-b10a-20261202-01}
kind=${1:?profile, fast 또는 paced}
suite=${2:?입력 이름}
tag=${3:?실행 식별자}
config=${B10_CONFIG:-configs/zipformer/cpu-efficient-blank025.toml}
display=${B10_DISPLAY:-final}
e0=data/evaluation/zipformer-e0-20261130-01
kiwi=runtimes/zipformer-caption-kiwi-0.25/python
py=.venv/bin/python
gap=2
case "$tag" in *[!a-zA-Z0-9_-]*) exit 2 ;; esac
case "$suite" in
  smoke|pilot|low-volume|silence|endpoint|seoul8|reading4|fixed100|cv24) manifest=$e0/$suite.jsonl ;;
  paired) manifest=results/optimization/zipformer-b5-2-20261201-01/inputs/paced.jsonl ;;
  onset) manifest=results/optimization/zipformer-b6a-20261130-01/onset-audit.jsonl ;;
  long1|long5|long10|long30|stress) manifest=$e0/$suite.jsonl; gap=0 ;;
  *) exit 2 ;;
esac
mkdir -p "$out"
path="$out/$suite-$kind-$tag"
if [[ -e "$path" || -e "$path.launcher.log" ]]; then
    printf '기존 실행을 보존합니다. %s\n' "$path" >&2
    exit 1
fi
cmd=("$py" -B scripts/edge_asr.py tools)
case "$kind" in
  profile)
    cmd+=(profile-zipformer --seconds "${4:?원음 길이}" --config "$config" --manifest "$manifest"
          --gap-s "$gap" --output "$path" --warmup-s 2.5)
    if [[ ${B10_TRACE:-plain} == ort ]]; then
      lib=$PWD/runtimes/asr-comparison-20261127-01/ort-profile/libedge_asr_ort_trace.so
      ort=$PWD/.venv/lib/python3.11/site-packages/sherpa_onnx/lib/libonnxruntime.so
      cmd=(env "LD_PRELOAD=$lib" "EDGE_ASR_ORT_LIBRARY=$ort" "${cmd[@]}" --ort-hook "$lib")
    fi
    ;;
  fast|paced)
    cmd+=(replay-asr --config "$config" --output "$path" --manifest "$manifest" --gap-s "$gap"
          --warmup-manifest "$e0/pilot.jsonl" --warmup-max-s 2.5 --trace-native)
    if [[ $kind == fast ]]; then
      cmd+=(--fast)
    else
      case "$display" in
        final) cmd+=(--caption-runtime "$kiwi");;
        0.5|1.0|1.5|adaptive) cmd+=(--caption-runtime "$kiwi" --caption-partial "$display");;
        *) exit 2 ;;
      esac
      if [[ ${B10_COMPACT_CAPTIONS:-0} == 1 ]]; then cmd+=(--compact-caption-log); fi
    fi
    ;;
  *) exit 2 ;;
esac
printf '%s %s\n' "$(date -Iseconds)" "$path"
B5_OUT="$out" B5_CPU_MAX_KHZ=1500000 bash experiments/zipformer_b5_1/run.sh guarded \
  "$py" -B scripts/edge_asr.py tools thermal-run --output "$path" --timeout-s 2100 \
  --temperature-policy operational --skip-temperature-admission -- "${cmd[@]}" \
  > "$path.launcher.log" 2>&1
