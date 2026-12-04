#!/usr/bin/env bash
# Reuse the V1.1 replay and clock guard for quantization tests.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
mode=${1:?micro or fast/paced/profile}
assets=$(realpath "${2:?verified asset directory}")
export B12_OUT=${B12_OUT:?new result directory}
export B12_CPU_MAX_KHZ=1500000
stock=configs/zipformer/cpu-efficient-blank025.toml
policy=/sys/devices/system/cpu/cpufreq/policy0
mkdir -p results/listener
exec 8>results/listener/inference.lock
flock -w 30 8
mkdir "$B12_OUT"
trap 'rc=$?; cat "$policy"/scaling_{max_freq,governor} > "$B12_OUT/restored.txt"; echo "$rc" > "$B12_OUT/exit.txt"' EXIT

disk_check() {
  sudo -n dmesg --color=never |
    sed -nE '/(I\/O error|EXT4-fs error|nvme.*(timeout|reset|controller is down))/Ip'
}
disk_check > "$B12_OUT/io-before.txt"
[[ ! -s "$B12_OUT/io-before.txt" ]]
git rev-parse HEAD > "$B12_OUT/commit.txt"
cat "$policy"/scaling_{max_freq,governor} > "$B12_OUT/initial-clock.txt"
vcgencmd get_throttled > "$B12_OUT/initial-throttled.txt"
(cd "$assets" && sha256sum -c SHA256SUMS) > "$B12_OUT/verified.txt"

if [[ "$mode" == micro ]]; then
  ort=$PWD/.venv/lib/python3.11/site-packages/sherpa_onnx/lib/libonnxruntime.so
  sha256sum "$ort" > "$B12_OUT/ort.txt"
  bench() {
    local name=$1 variant=$2 profile=$3
    shift 3
    "$assets/bench" "$ort" "$variant" 512 "$profile" "$@" > "$B12_OUT/$name.json"       2> "$B12_OUT/$name.log"
  }
  export -f bench
  export assets ort
  cat > "$B12_OUT/commands.sh" <<'INNER'
set -euo pipefail
for repetition in a b; do
  for variant in dynamic fp32 w4a8-b32 w4a8-b64 w4a8-b128 w4a8-asym64 w4af-b64; do
    bench "matrix-hot-$variant-$repetition" "$variant" - "$assets/probes/m2-n2560-k768-0"
    bench "matrix-rotate-$variant-$repetition" "$variant" - "$assets"/probes/m2-*
  done
  for variant in dynamic fp32 w4a8-b64 w4af-b64; do
    bench "ffn-hot-$variant-$repetition" "$variant" - "$assets/probes/ffn-0"
    bench "ffn-rotate-$variant-$repetition" "$variant" - "$assets"/probes/ffn-*
  done
done
for variant in dynamic w4a8-b64 w4af-b64; do
  bench "profile-$variant" "$variant" "$B12_OUT/profile-$variant" "$assets/probes/ffn-0"
done
INNER
  B5_OUT="$B12_OUT" B5_CPU_MAX_KHZ="$B12_CPU_MAX_KHZ" \
    bash experiments/zipformer_b5_1/run.sh guarded bash "$B12_OUT/commands.sh" \
    > "$B12_OUT/guard.log" 2>&1
else
  suite=${3:?E0 suite}
  shift 3
  for variant; do
    config=$stock
    [[ "$variant" =~ ^[a-zA-Z0-9_-]+$ ]]
    if [[ "$variant" != stock ]]; then
      candidate="$assets/$variant.onnx"
      [[ -f "$candidate" ]]
      if [[ "$mode" == profile ]]; then
        # The pinned native trace identifies transducer roles from model filenames.
        mkdir -p "$assets/encoder-profile"
        alias="$assets/encoder-profile/encoder-$variant.onnx"
        if [[ ! -e "$alias" ]]; then ln -L "$candidate" "$alias"; fi
        [[ "$candidate" -ef "$alias" ]]
        candidate=$alias
      fi
      config="$B12_OUT/$variant.toml"
      sed "s|^encoder = .*|encoder = \"$candidate\"|" "$stock" > "$config"
    fi
    observer=
    rc=0
    if [[ "$mode" == paced ]]; then
      path="$B12_OUT/$suite-paced-100-$variant"
      PYTHONPATH=src .venv/bin/python -B experiments/zipformer_b10b/sample_pss.py \
        "$path" "$path.pss.jsonl" --pmic 8>&- &
      observer=$!
    fi
    B12_CONFIG="$config" bash experiments/zipformer_b12a/run.sh \
      "$mode" "$suite" 100 "$variant" "${B12_SECONDS:-}" || rc=$?
    if [[ -n "$observer" ]]; then
      if ((rc)); then kill "$observer" 2>/dev/null || true; fi
      wait "$observer" || true
    fi
    if ((rc)); then exit "$rc"; fi
    disk_check > "$B12_OUT/io-$variant.txt"
    [[ ! -s "$B12_OUT/io-$variant.txt" ]]
  done
fi
vcgencmd get_throttled > "$B12_OUT/final-throttled.txt"
disk_check > "$B12_OUT/io-after.txt"
[[ ! -s "$B12_OUT/io-after.txt" ]]
