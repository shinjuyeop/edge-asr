#!/usr/bin/env bash
set -euo pipefail
root=$(git rev-parse --show-toplevel)
cd "$root"
mode=${1:?edge, live or full}
suite=${2:?E0 suite}
pace=${3:-paced}
out="$root/${B9_OUT:-results/optimization/hybrid-b9-20261201-01}"
upstream=${HYBRID_ROOT:-$(dirname "$root")/hybrid-asr-b9-reference}
e0="$root/data/evaluation/zipformer-e0-20261130-01"
gap=2
case "$suite" in
  smoke|pilot|fixed100|seoul8|reading4|cv24|low-volume) manifest="$e0/$suite.jsonl" ;;
  paired) manifest="$root/results/optimization/zipformer-b5-2-20261201-01/inputs/paced.jsonl" ;;
  onset) manifest="$root/results/optimization/zipformer-b5-1-20261201-01/onset-prefix.jsonl" ;;
  long5|long10) manifest="$e0/$suite.jsonl"; gap=0 ;;
  *) printf 'E0 개발 자료만 지원합니다. %s\n' "$suite" >&2; exit 2 ;;
esac
flags=()
case "$pace" in paced) ;; fast) flags+=(--fast) ;; *) exit 2 ;; esac
destination="$out/$suite-$mode-$pace"
[[ ! -e "$destination" && ! -e "$destination.launcher.log" ]]
mkdir -p "$out"
launcher=("$root/.venv/bin/python" -B "$root/scripts/edge_asr.py" tools thermal-run
  --output "$destination" --timeout-s 2000 --temperature-policy operational --skip-temperature-admission --)
input=(--manifest "$manifest" --warmup-manifest "$e0/pilot.jsonl" --output "$destination" --gap-s "$gap")
case "$mode" in
  edge)
    [[ $pace == fast ]] || flags+=(--caption-runtime "$root/runtimes/zipformer-caption-kiwi-0.25/python")
    [[ ${B9_TRACE_NATIVE:-1} == 0 ]] || flags+=(--trace-native)
    worker=("$root/.venv/bin/python" -B "$root/scripts/edge_asr.py" tools replay-asr
      --config "$root/configs/zipformer/cpu-efficient-blank025.toml" --warmup-max-s 2.5
      "${input[@]}" "${flags[@]}")
    ;;
  live|full)
    worker=(env "PYTHONPATH=$root/src:$upstream" OPENBLAS_NUM_THREADS=1
      bash -c 'cd "$1"; shift; exec "$@"' _ "$upstream" "$upstream/.venv/bin/python"
      -B "${B9_HYBRID_DRIVER:-$root/experiments/hybrid_b9/replay.py}" --mode "$mode" "${input[@]}" "${flags[@]}")
    ;;
  *) exit 2 ;;
esac
export B5_CPU_MAX_KHZ=1500000 B5_OUT=$out
printf '%s %s\n' "$(date -Iseconds)" "$destination"
bash experiments/zipformer_b5_1/run.sh guarded "${launcher[@]}" "${worker[@]}" > "$destination.launcher.log" 2>&1
