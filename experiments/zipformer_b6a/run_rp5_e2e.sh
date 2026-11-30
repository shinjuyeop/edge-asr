#!/usr/bin/env bash
# RP5 1.5GHz B6-A 통합 끝단-끝단(sherpa-onnx) 평가 러너 (batch_a: 고속 L0/onset/L2, batch_b: 1배속 L1 Pilot 17개, batch_c: 고속 L3 172개).
set -euo pipefail
cd /home/deepet/projects/edge-asr

MODE=${1:?usage: run_rp5_e2e.sh batch_a|batch_b|batch_c}
OUT=results/optimization/zipformer-b6a-20261130-01/e2e-1500
mkdir -p "$OUT"

ORT_LIB=$(.venv/bin/python -c 'import sherpa_onnx, pathlib; print(next(pathlib.Path(sherpa_onnx.__file__).parent.rglob("libonnxruntime.so*")))')
echo "ORT_LIB=$ORT_LIB"

for v in a3n-a16stem a3n-a16body; do
  mkdir -p "models/zipformer-b6a-20261130-01/dir-$v"
  ln -sf "$PWD/models/zipformer-b6a-20261130-01/${v}.hef" "models/zipformer-b6a-20261130-01/dir-$v/a3n.hef"
done

restore() {
  echo 2400000 | sudo tee /sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq >/dev/null
}
trap restore EXIT
echo 1500000 | sudo tee /sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq >/dev/null
echo "CPU freq locked: $(cat /sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq)"

run_cpu() {
  local tag=$1 manifest=$2 fast=$3
  local run="$OUT/${tag}-b0"
  [ -f "$run/worker.json" ] && echo "SKIP existing $run" && return 0
  local fflag=""
  [ "$fast" = "1" ] && fflag="--fast"
  .venv/bin/python scripts/edge_asr.py tools thermal-run \
    --output "$run" --timeout-s 1200 --temperature-policy operational --skip-temperature-admission -- \
    .venv/bin/python scripts/edge_asr.py tools replay-asr \
      --config configs/zipformer/b0.toml --manifest "$manifest" --output "$run" \
      --gap-s 2 --warmup-max-s 2.5 $fflag
}

run_h0() {
  local tag=$1 manifest=$2 fast=$3
  local run="$OUT/${tag}-h0"
  [ -f "$run/worker.json" ] && echo "SKIP existing $run" && return 0
  local fflag=""
  [ "$fast" = "1" ] && fflag="--fast"
  .venv/bin/python scripts/edge_asr.py tools thermal-run \
    --output "$run" --timeout-s 1200 --temperature-policy operational --skip-temperature-admission -- \
    env LD_PRELOAD="$PWD/models/zipformer-b3-20261130-01/libb3-full.so" \
        EDGE_ASR_ORT_LIBRARY="$ORT_LIB" \
        EDGE_ASR_B3_ASSETS="$PWD/models/zipformer-b3-20261130-01/fullcal" \
        EDGE_ASR_B4_H0_HEF="$PWD/models/zipformer-b3-20261130-01/fullcal/a3n.hef" \
    .venv/bin/python scripts/edge_asr.py tools replay-asr \
      --config configs/zipformer/b4-h0.toml --manifest "$manifest" --output "$run" \
      --gap-s 2 --warmup-max-s 2.5 $fflag
}

run_a3n_var() {
  local v=$1 manifest=$2 tag=$3 fast=$4
  local run="$OUT/${tag}-${v}"
  [ -f "$run/worker.json" ] && echo "SKIP existing $run" && return 0
  local fflag=""
  [ "$fast" = "1" ] && fflag="--fast"
  .venv/bin/python scripts/edge_asr.py tools thermal-run \
    --output "$run" --timeout-s 1200 --temperature-policy operational --skip-temperature-admission -- \
    env LD_PRELOAD="$PWD/models/zipformer-b3-20261130-01/libb3-full.so" \
        EDGE_ASR_ORT_LIBRARY="$ORT_LIB" \
        EDGE_ASR_B3_ASSETS="$PWD/models/zipformer-b6a-20261130-01/dir-$v" \
    .venv/bin/python scripts/edge_asr.py tools replay-asr \
      --config configs/zipformer/b4-h0.toml --manifest "$manifest" --output "$run" \
      --gap-s 2 --warmup-max-s 2.5 $fflag
}

run_b6a() {
  local name=$1 cfg=$2 manifest=$3 tag=$4 fast=$5
  local run="$OUT/${tag}-${name}"
  [ -f "$run/worker.json" ] && echo "SKIP existing $run" && return 0
  local fflag=""
  [ "$fast" = "1" ] && fflag="--fast"
  .venv/bin/python scripts/edge_asr.py tools thermal-run \
    --output "$run" --timeout-s 1200 --temperature-policy operational --skip-temperature-admission -- \
    env LD_PRELOAD="$PWD/models/zipformer-b6a-20261130-01/libb6a.so" \
        EDGE_ASR_ORT_LIBRARY="$ORT_LIB" \
        EDGE_ASR_B6A_ASSETS="$PWD/models/zipformer-b6a-20261130-01" \
    .venv/bin/python scripts/edge_asr.py tools replay-asr \
      --config "$cfg" --manifest "$manifest" --output "$run" \
      --gap-s 2 --warmup-max-s 2.5 $fflag
}

SMOKE=data/evaluation/zipformer-e0-20261130-01/smoke.jsonl
ONSET=results/optimization/zipformer-b6a-20261130-01/onset-audit.jsonl
LOWVOL=data/evaluation/zipformer-e0-20261130-01/low-volume.jsonl
ENDPT=data/evaluation/zipformer-e0-20261130-01/endpoint.jsonl
PILOT=data/evaluation/zipformer-e0-20261130-01/pilot.jsonl
L3=data/evaluation/zipformer-e0-20261130-01/l3.jsonl

if [ "$MODE" = "batch_a" ]; then
  # 1) L0 Smoke (fast @ 1.5GHz)
  run_cpu smoke "$SMOKE" 1
  run_b6a s4_l0_tail2 models/zipformer-b6a-20261130-01/s4_l0_tail2.toml "$SMOKE" smoke 1
  run_b6a h4_a3n_ffn1 models/zipformer-b6a-20261130-01/h4_a3n_ffn1.toml "$SMOKE" smoke 1
  run_b6a s4_l0       models/zipformer-b6a-20261130-01/s4_l0.toml       "$SMOKE" smoke 1

  # 2) onset-audit (fast @ 1.5GHz)
  run_b6a s4_l0_tail2 models/zipformer-b6a-20261130-01/s4_l0_tail2.toml "$ONSET" onset 1
  run_b6a h4_a3n_ffn1 models/zipformer-b6a-20261130-01/h4_a3n_ffn1.toml "$ONSET" onset 1

  # 3) L2 low-volume (fast @ 1.5GHz)
  run_b6a s4_l0_tail2 models/zipformer-b6a-20261130-01/s4_l0_tail2.toml "$LOWVOL" lowvol 1
  run_b6a h4_a3n_ffn1 models/zipformer-b6a-20261130-01/h4_a3n_ffn1.toml "$LOWVOL" lowvol 1
  run_a3n_var a3n-a16stem "$LOWVOL" lowvol 1

  # 4) L2 endpoint (fast @ 1.5GHz)
  run_cpu endpt "$ENDPT" 1
  run_b6a s4_l0_tail2 models/zipformer-b6a-20261130-01/s4_l0_tail2.toml "$ENDPT" endpt 1
  run_b6a h4_a3n_ffn1 models/zipformer-b6a-20261130-01/h4_a3n_ffn1.toml "$ENDPT" endpt 1
  echo "BATCH_A_DONE"
elif [ "$MODE" = "batch_b" ]; then
  # 1) Remaining Batch A: L2 endpoint (fast) + L0 stream-parity (1x paced)
  run_cpu endpt "$ENDPT" 1
  run_b6a s4_l0_tail2 models/zipformer-b6a-20261130-01/s4_l0_tail2.toml "$ENDPT" endpt 1
  run_b6a h4_a3n_ffn1 models/zipformer-b6a-20261130-01/h4_a3n_ffn1.toml "$ENDPT" endpt 1
  run_b6a h4_a3n_ffn1 models/zipformer-b6a-20261130-01/h4_a3n_ffn1.toml "$SMOKE" smoke-paced 0
  run_b6a s4_l0_tail2 models/zipformer-b6a-20261130-01/s4_l0_tail2.toml "$SMOKE" smoke-paced 0
  .venv/bin/python scripts/edge_asr.py tools stream-parity "$OUT/smoke-paced-h4_a3n_ffn1" "$OUT/smoke-h4_a3n_ffn1"
  .venv/bin/python scripts/edge_asr.py tools stream-parity "$OUT/smoke-paced-s4_l0_tail2" "$OUT/smoke-s4_l0_tail2"

  # 2) Actual 1x paced L1 Pilot (17 utterances) @ 1.5GHz same-day controlled comparison (5 arms)
  run_cpu pilot-paced "$PILOT" 0
  run_h0  pilot-paced "$PILOT" 0
  run_a3n_var a3n-a16body "$PILOT" pilot-paced 0
  run_b6a h4_a3n_ffn1 models/zipformer-b6a-20261130-01/h4_a3n_ffn1.toml "$PILOT" pilot-paced 0
  run_b6a s4_l0_tail2 models/zipformer-b6a-20261130-01/s4_l0_tail2.toml "$PILOT" pilot-paced 0
  echo "BATCH_B_DONE"
elif [ "$MODE" = "batch_c" ]; then
  # L3 fast @ 1.5GHz for top candidates
  [ ! -f "$L3" ] && L3=$(ls data/evaluation/zipformer-e0-20261130-01/*172*.jsonl data/evaluation/zipformer-e0-20261130-01/dev*.jsonl 2>/dev/null | head -n 1)
  echo "L3=$L3"
  run_a3n_var a3n-a16body "$L3" l3-fast 1
  run_b6a h4_a3n_ffn1 models/zipformer-b6a-20261130-01/h4_a3n_ffn1.toml "$L3" l3-fast 1
  run_b6a s4_l0_tail2 models/zipformer-b6a-20261130-01/s4_l0_tail2.toml "$L3" l3-fast 1
  echo "BATCH_C_DONE"
fi
