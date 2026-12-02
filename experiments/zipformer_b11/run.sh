#!/usr/bin/env bash
# RP5 독립 FFN·Stack 시험과 계측 분리. 기존 운영 환경에는 설치하지 않는다.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
assets=$(realpath "${1:?ARM 자산 경로}")
out=${2:?새 결과 경로}
perf_usr=${3:?기존 ARM perf 패키지 usr 경로}
mkdir "$out"
exec 8>results/listener/inference.lock
flock -n 8
trap 'rc=$?; cat /sys/devices/system/cpu/cpufreq/policy0/scaling_{max_freq,governor} > "$out/restored.txt"; printf "%s %d\n" "$(date -Iseconds)" "$rc" > "$out/finished.txt"' EXIT
ort=$PWD/.venv/lib/python3.11/site-packages/sherpa_onnx/lib/libonnxruntime.so
(cd "$assets" && sha256sum -c SHA256SUMS) > "$out/assets-verified.txt"
{
  git rev-parse HEAD
  uname -a
  awk '/^Features/ {print;exit}' /proc/cpuinfo
  sha256sum "$ort"
} > "$out/environment.txt"
B5_OUT=$out B5_CPU_MAX_KHZ=1500000 bash experiments/zipformer_b5_1/run.sh guarded bash -s -- \
  "$out" "$assets" "$ort" "$perf_usr" <<'RUNS'
set -euo pipefail
out=$1 assets=$2 ort=$3 perf_usr=$4
status() {
  date -Iseconds
  cat /sys/devices/system/cpu/cpufreq/policy0/scaling_{max_freq,governor}
  vcgencmd measure_clock arm
  vcgencmd measure_temp
  vcgencmd get_throttled
}
PYTHONPATH=src .venv/bin/python -B -m experiments.zipformer_b10c.features "$out/features" --long5
cp "$assets/features/"*.f32 "$out/features/"
cp "$assets/features/features.json" "$out/features/b10c-features.json"
status > "$out/stack-before.txt"
prlimit --as=4294967296 -- "$assets/stack" "$ort" "$assets/graphs" "$out/features" "$out/taps" \
  normal low-volume natural silence-resume long5 > "$out/stack.json" 2> "$out/stack.log"
status > "$out/stack-after.txt"
bench() {
  local candidate=$1 mode=$2 scope=$3 repeat=$4
  printf '%s %s %s %s\n' "$(date -Iseconds)" "$candidate" "$mode" "$repeat"
  status > "$out/$candidate-$mode-$repeat-before.txt"
  prlimit --as=4294967296 -- "$assets/ffn" "$ort" "$assets/graphs" "$out/taps" \
    "$candidate" "$mode" 800 "$scope" > "$out/$candidate-$mode-$repeat.json" 2> "$out/$candidate-$mode-$repeat.log"
  status > "$out/$candidate-$mode-$repeat-after.txt"
}
bench ort rotating verify check
bench xnn rotating verify check
for mode in hot rotating; do
  bench ort "$mode" timing a
  bench xnn "$mode" timing a
  bench xnn "$mode" timing b
  bench ort "$mode" timing b
  for engine in ort xnn; do
    # The counters include process initialization, and stay separate from latency trials.
    if ! env "LD_LIBRARY_PATH=$perf_usr/lib/aarch64-linux-gnu" "$perf_usr/bin/perf" stat -x, \
      -o "$out/pmu-$engine-$mode.csv" \
      -e task-clock,cycles:u,instructions:u,l1d_cache_refill:u,l2d_cache_refill:u,mem_access:u,stall_backend:u \
      -- "$assets/ffn" "$ort" "$assets/graphs" "$out/taps" "$engine" "$mode" 7000 timing \
      > "$out/pmu-$engine-$mode.json" 2> "$out/pmu-$engine-$mode.log"; then
      printf 'PMU 실행 실패 %s %s\n' "$engine" "$mode" >&2
    fi
  done
done
RUNS
