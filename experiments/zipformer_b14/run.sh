#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
mode=${1:?fast or paced}
suite=${2:?E0 suite}
shift 2
[[ "$mode" == fast || "$mode" == paced ]]
out=${B14_OUT:?new output directory}
stock=configs/zipformer/cpu-efficient-blank025.toml
mkdir -p results/listener
exec 8>results/listener/inference.lock
flock -w 45 8
mkdir "$out"
policy=/sys/devices/system/cpu/cpufreq/policy0
trap 'rc=$?; cat "$policy"/scaling_{max_freq,governor} > "$out/restored.txt"; printf "%s\n" "$rc" > "$out/exit.txt"' EXIT
git rev-parse HEAD > "$out/source-commit.txt"
cat "$policy"/scaling_{max_freq,governor} > "$out/initial-clock.txt"
vcgencmd get_throttled > "$out/initial-throttled.txt"
disk_check() {
  sudo -n dmesg --color=never | sed -nE '/(I\/O error|EXT4-fs error|nvme.*(timeout|reset|controller is down))/Ip'
}
disk_check > "$out/io-before.txt"
[[ ! -s "$out/io-before.txt" ]]
for variant; do
  cfg=$stock
  period=100
  spacing=0.5
  gain=
  on_decode=0
  arena=
  duration=
  compact=0
  case "$variant" in
    stock) ;;
    gain) gain=speech_slew9 ;;
    endpoint10|endpoint08)
      duration=1.0
      if [[ "$variant" == endpoint08 ]]; then duration=0.8; fi
      ;;
    feed80) period=80 ;;
    space028) spacing=0.28 ;;
    results) on_decode=1 ;;
    logs) compact=1 ;;
    arena) arena=2 ;;
    integrated)
      period=${B14_INTEGRATED_INPUT:-80}
      spacing=${B14_INTEGRATED_CAPTION:-0.28}
      duration=${B14_INTEGRATED_ENDPOINT:-}
      on_decode=1
      compact=1
      [[ "$period" == 80 || "$period" == 100 ]]
      [[ "$spacing" == 0.28 || "$spacing" == 0.5 ]]
      [[ -z "$duration" || "$duration" == 0.8 || "$duration" == 1.0 ]]
      ;;
    *) exit 2 ;;
  esac
  if [[ -n "$duration" ]]; then
    cfg="$out/$variant.toml"
    sed "s/^endpoint_silence_s = .*/endpoint_silence_s = $duration/" "$stock" > "$cfg"
  fi
  path="$out/$suite-$mode-$period-$variant"
  observer=
  if [[ "$mode" == paced || ${B14_MEMORY_FAST:-0} == 1 ]]; then
    PYTHONPATH=src .venv/bin/python -B experiments/zipformer_b10b/sample_pss.py \
      "$path" "$path.pss.jsonl" --pmic --system-cpu 8>&- &
    observer=$!
  fi
  rc=0
  B12_OUT="$out" B12_CPU_MAX_KHZ=1500000 B12_CONFIG="$cfg" B12_INPUT_GAIN="$gain" \
    B12_CAPTION_PARTIAL="$spacing" B12_RESULT_ON_DECODE="$on_decode" B12_ARENA_MAX="$arena" \
    B12_COMPACT_DECODER_LOG="$compact" \
    bash experiments/zipformer_b12a/run.sh "$mode" "$suite" "$period" "$variant" || rc=$?
  if [[ -n "$observer" ]]; then
    if ((rc)); then kill "$observer" 2>/dev/null || true; fi
    wait "$observer" || true
  fi
  if ((rc)); then exit "$rc"; fi
  disk_check > "$out/io-$variant.txt"
  [[ ! -s "$out/io-$variant.txt" ]]
done
vcgencmd get_throttled > "$out/final-throttled.txt"
