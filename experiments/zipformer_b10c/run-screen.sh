#!/usr/bin/env bash
# Diagnostic kernels only. Reuses the stock runtime and records board state separately.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
out=${B10_OUT:?새 실측 경로}
assets=${1:?ARM 실험 자산 디렉터리}
taps=${2:-"$out/taps"}
graphs=${3:-"$assets/graphs"}
mkdir "$out"
exec 8>results/listener/inference.lock
flock -n 8
trap 'rc=$?; printf "%s %s\n" "$(date -Iseconds)" "$rc" > "$out/finished.txt"' EXIT
ort=$PWD/.venv/lib/python3.11/site-packages/sherpa_onnx/lib/libonnxruntime.so
(
  cd "$assets"
  sha256sum -c SHA256SUMS
) > "$out/assets-verified.txt"
{
  git rev-parse HEAD
  uname -a
  awk '/^Features/ {print;exit}' /proc/cpuinfo
  sha256sum "$ort"
} > "$out/environment.txt"
if [[ $# == 1 ]]; then
  PYTHONPATH=src .venv/bin/python -B -m experiments.zipformer_b10c.features "$out/features"
else
  sha256sum "$taps"/*.f32 "$graphs/cases.tsv" > "$out/reused-inputs.SHA256SUMS"
fi
export B5_OUT=$out B5_CPU_MAX_KHZ=1500000
bash experiments/zipformer_b5_1/run.sh guarded bash -s -- "$out" "$assets" "$ort" "$taps" "$graphs" <<'RUNS'
set -euo pipefail
out=$1 assets=$2 ort=$3 taps=$4 graphs=$5
status() {
  printf '%s\n' "$(date -Iseconds)"
  cat /sys/devices/system/cpu/cpufreq/policy0/scaling_{max_freq,governor}
  vcgencmd measure_clock arm
  vcgencmd measure_temp
  vcgencmd get_throttled
}
if [[ -d "$out/features" ]]; then
  status > "$out/before-capture.txt"
  prlimit --as=4294967296 -- "$assets/capture-arm" "$ort" "$graphs" "$out/features" "$taps" \
    > "$out/capture.json" 2> "$out/capture.log"
fi
for tag in 2-a 1-a 2-b; do
  status > "$out/$tag-before.txt"
  prlimit --as=4294967296 -- "$assets/bench-arm" "$ort" "$assets/libb10c-arm.so" "$graphs" \
    "$taps" "${tag%%-*}" > "$out/bench-$tag.json" 2> "$out/bench-$tag.log"
  status > "$out/$tag-after.txt"
done
RUNS
