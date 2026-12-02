#!/usr/bin/env bash
# Full Encoder audit and ASR gates. All output paths are new.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
out=${B10_OUT:?새 실측 경로}
assets=${1:?ARM 실험 자산 경로}
initial=${2:?원음 특징 실측 경로}
phase=${3:-screen}
mkdir "$out"
exec 8>results/listener/inference.lock
flock -n 8
trap 'rc=$?; printf "%s %s\n" "$(date -Iseconds)" "$rc" > "$out/finished.txt"' EXIT
(
  cd "$assets"
  sha256sum -c SHA256SUMS
) > "$out/assets-verified.txt"
ort=$PWD/.venv/lib/python3.11/site-packages/sherpa_onnx/lib/libonnxruntime.so
cfg=configs/zipformer/cpu-efficient-blank025.toml
base=$PWD/models/asr-comparison-20261127-01/zipformer-174m-320ms/encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx
candidate="$assets/encoder-b10c.int8.onnx"
shim="$assets/libb10c-arm.so"
runner=experiments/zipformer_b10a/run.sh
guard=experiments/zipformer_b5_1/run.sh
py=.venv/bin/python
test -r "$base" && test -r "$candidate"
"$py" -B - "$cfg" "$candidate" "$out/q2.toml" <<'PY'
import json
import sys
from pathlib import Path
source, encoder, target = map(Path, sys.argv[1:])
lines = source.read_text().splitlines(keepends=True)
lines = [f"encoder = {json.dumps(str(encoder))}\n" if row.startswith("encoder = ") else row for row in lines]
with target.open("x") as stream:
    stream.writelines(lines)
PY
{
  git rev-parse HEAD
  uname -a
  sha256sum "$ort" "$cfg" "$out/q2.toml" "$base" "$candidate" "$shim"
} > "$out/environment.txt"
export B5_OUT=$out B5_CPU_MAX_KHZ=1500000
arm() {
  local method=$1; shift
  if [[ $method == stock ]]; then
    bash "$runner" "$@"
  else
    B10_CONFIG="$out/q2.toml" EDGE_ASR_ORT_LIBRARY="$ort" LD_PRELOAD="$shim" bash "$runner" "$@"
  fi
}
cool() {
  for attempt in {1..36}; do
    if (( $(cat /sys/class/thermal/thermal_zone0/temp) <= 69500 )); then return; fi
    sleep 5
  done
}
case "$phase" in
  screen)
    cool
    bash "$guard" guarded bash -c '
      destination=$1; log=$2; shift 2
      exec prlimit --as=4294967296 -- "$@" > "$destination" 2> "$log"
    ' -- "$out/encoder-compare.json" "$out/encoder-compare.log" \
      "$assets/capture-arm" "$ort" "$initial/features" "$base" "$candidate" "$shim" \
      > "$out/encoder-guard.log"
    "$py" -B - "$out/encoder-compare.json" <<'PY'
import json
import sys
from pathlib import Path
r = json.loads(Path(sys.argv[1]).read_text())
if r["changed_ports"]:
    raise SystemExit(f"Encoder output mismatch: {r['changed_ports']}")
PY
    cool; arm stock fast smoke stock
    cool; arm q2 fast smoke q2
    PYTHONPATH=src "$py" -B - "$out" <<'PY'
import sys
from pathlib import Path
from edge_asr.tools.reports.stream_parity import compare
p = Path(sys.argv[1])
r = compare([p/"smoke-fast-stock", p/"smoke-fast-q2"], pacing_modes=("unpaced","unpaced"))
for key in ("audio", "runtime", "settings", "finished", "coverage", "events", "segments"):
    if not r["checks"][key]:
        raise SystemExit(f"L0 parity failure: {r}")
if r["native_tokens"] is not True:
    raise SystemExit("L0 native token mismatch")
PY
    for seconds in 1 3 5; do
      cool
      arm stock profile long1 "stock-${seconds}s-a" "$seconds"
      arm q2 profile long1 "q2-${seconds}s-a" "$seconds"
      arm q2 profile long1 "q2-${seconds}s-b" "$seconds"
      arm stock profile long1 "stock-${seconds}s-b" "$seconds"
    done
    ;;
  replay)
    for suite in pilot low-volume onset silence endpoint cv24; do
      cool; arm stock fast "$suite" stock
      cool; arm q2 fast "$suite" q2
    done
    cool; B10_DISPLAY=0.5 B10_COMPACT_CAPTIONS=1 arm stock paced paired stock
    cool; B10_DISPLAY=0.5 B10_COMPACT_CAPTIONS=1 arm q2 paced paired q2
    ;;
  studio)
    cool; B10_DISPLAY=0.5 B10_COMPACT_CAPTIONS=1 arm stock paced paired stock
    cool; B10_DISPLAY=0.5 B10_COMPACT_CAPTIONS=1 arm q2 paced paired q2
    ;;
  *) exit 2 ;;
esac
