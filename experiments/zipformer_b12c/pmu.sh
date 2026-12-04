#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
perf_usr=$(realpath "${1:?previous ARM perf package usr directory}")
assets=$(realpath "${2:?verified benchmark asset directory}")
ort=$PWD/.venv/lib/python3.11/site-packages/sherpa_onnx/lib/libonnxruntime.so
out=${B12_OUT:?new PMU result directory}
mkdir "$out"
exec 8>results/listener/inference.lock
flock -w 120 8
export LD_LIBRARY_PATH="$perf_usr/lib/aarch64-linux-gnu"
perf="$perf_usr/bin/perf"
"$perf" --version > "$out/version.txt"
"$perf" list > "$out/events.txt"
printf '%s\n' "$(git rev-parse HEAD)" > "$out/commit.txt"
for variant in dynamic w4a8-b64 w4af-b64; do
  B5_OUT="$out" bash experiments/zipformer_b5_1/run.sh guarded "$perf" record -F 1001 -e cycles:u \
    -o "$out/$variant.data" -- "$assets/bench" "$ort" "$variant" 12000 - "$assets/probes/ffn-0" \
    > "$out/$variant.json" 2> "$out/$variant.log"
  "$perf" report --stdio --percent-limit 0.15 -i "$out/$variant.data" > "$out/$variant.report"
  B5_OUT="$out" bash experiments/zipformer_b5_1/run.sh guarded "$perf" stat -x , \
    -e cycles,instructions,cache-references,cache-misses -o "$out/$variant.stat.csv" -- \
    "$assets/bench" "$ort" "$variant" 8000 - "$assets/probes/ffn-0" \
    > "$out/$variant-stat.json" 2> "$out/$variant-stat.log"
done
cat /sys/devices/system/cpu/cpufreq/policy0/scaling_{max_freq,governor} > "$out/restored.txt"
