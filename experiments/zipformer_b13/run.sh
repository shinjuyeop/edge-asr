#!/usr/bin/env bash
# Use the existing E0 thermal guard and replay entry points with all trained components.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
mode=${1:?fast or paced}
suite=${2:?evaluation suite}
assets=${3:?local model directory}
shift 3
[[ "$mode" == fast || "$mode" == paced ]]
out=${B12_OUT:?new output directory}
b12=experiments/zipformer_b12a/run.sh
stock=configs/zipformer/cpu-efficient-blank025.toml
native160=configs/zipformer/b12a-native-160-int8.toml
policy=/sys/devices/system/cpu/cpufreq/policy0
mkdir -p results/listener
exec 8>results/listener/inference.lock
flock -w 45 8
mkdir "$out"
trap 'rc=$?; cat "$policy"/scaling_{max_freq,governor} > "$out/restored.txt"; echo "$rc" > "$out/exit.txt"' EXIT
git rev-parse HEAD > "$out/commit.txt"
cat "$policy"/scaling_{max_freq,governor} > "$out/initial-clock.txt"
vcgencmd get_throttled > "$out/initial-throttled.txt"
export B12_CPU_MAX_KHZ=1500000 B12_OUT
disk_check() {
  sudo -n dmesg --color=never |
    sed -nE '/(I\/O error|EXT4-fs error|nvme.*(timeout|reset|controller is down))/Ip'
}
disk_check > "$out/io-before.txt"
[[ ! -s "$out/io-before.txt" ]]

for variant; do
    [[ "$variant" =~ ^[a-zA-Z0-9_-]+$ ]]
    config="$out/$variant.toml"
    case "$variant" in
        stock) config=$stock ;;
        native160) config=$native160 ;;
        native160-beam4)
            sed 's/"greedy_search"/"modified_beam_search"\nmax_active_paths = 4/' "$native160" > "$config"
            ;;
        *)
            dir="$assets/$variant"
            (cd "$dir" && sha256sum -c SHA256SUMS) > "$out/$variant-verified.txt"
            sed -e "s|^path = .*|path = \"$dir\"|" \
                -e 's|^encoder = .*|encoder = "encoder.onnx"|' \
                -e 's|^decoder = .*|decoder = "decoder.onnx"|' \
                -e 's|^joiner = .*|joiner = "joiner.onnx"|' \
                "$stock" > "$config"
            ;;
    esac
    observer=
    if [[ "$mode" == paced ]]; then
        path="$out/$suite-paced-100-$variant"
        PYTHONPATH=src .venv/bin/python -B experiments/zipformer_b10b/sample_pss.py \
            "$path" "$path.pss.jsonl" --pmic 8>&- &
        observer=$!
    fi
    rc=0
    B12_CONFIG="$config" bash "$b12" "$mode" "$suite" 100 "$variant" || rc=$?
    if [[ -n "$observer" ]]; then
        if ((rc)); then kill "$observer" 2>/dev/null || true; fi
        wait "$observer" || true
    fi
    if ((rc)); then exit "$rc"; fi
    disk_check > "$out/io-$variant.txt"
    [[ ! -s "$out/io-$variant.txt" ]]
done
vcgencmd get_throttled > "$out/final-throttled.txt"
