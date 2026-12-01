#!/usr/bin/env bash
# 기존 열 가드와 E0 스트림을 사용한다. 모델 가중치는 기준 설정에서 읽는다.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
root=$PWD
out=${B6_OUT:-results/optimization/zipformer-b6b-20261201-01}
guard=experiments/zipformer_b5_1/run.sh
py=.venv/bin/python
e0=data/evaluation/zipformer-e0-20261130-01
mode=${1:?replay 또는 profile}
penalty=${2:?0 또는 0.25}
threads=${3:?1~4 스레드}
preset=${4:?ORT 옵션 구성}
dataset=${5:?E0 개발 자료}
tag=${6:?실행 식별자}
case "$penalty" in 0|0.25) ;; *) exit 2 ;; esac
case "$threads" in 1|2|3|4) ;; *) exit 2 ;; esac
case "$tag" in *[!a-zA-Z0-9_-]*) exit 2 ;; esac
case "$dataset" in
  smoke|pilot|endpoint|silence|low-volume|fixed100|seoul8|reading4|cv24|cv36|long1|long5|long10)
    manifest=$e0/$dataset.jsonl ;;
  onset) manifest=results/optimization/zipformer-b6a-20261130-01/onset-audit.jsonl ;;
  custom) manifest=${B5_MANIFEST:?custom에는 B5_MANIFEST 필요} ;;
  *) exit 2 ;;
esac
export B5_OUT=$out
clock=${B5_CPU_MAX_KHZ:-1500000}
mkdir -p "$out/configs"
cfg="$out/configs/p$penalty-t$threads-$preset.toml"
"$py" -B - "$cfg" "$penalty" "$threads" "$preset" <<'PY'
import re
import sys
from pathlib import Path

config = Path(sys.argv[1])
penalty, threads, preset = sys.argv[2:]
options = {
    "default": "",
    "sleep": "SessionConfig.session.intra_op.allow_spinning=0\n",
    "spin100": "SessionConfig.session.intra_op.spin_duration_us=100\n",
    "spin1000": "SessionConfig.session.intra_op.spin_duration_us=1000\n",
    "extended": "GraphOptimizationLevel=2\n",
    "no-pattern": "EnableMemPattern=0\n",
    "no-arena": "EnableCpuMemArena=0\n",
    "no-prepack": "SessionConfig.session.disable_prepacking=1\n",
    "no-kleidi": "SessionConfig.mlas.disable_kleidiai=1\n",
}
def preserve(path, text):
    if path.exists():
        if path.read_text() != text:
            raise ValueError(f"기존 실행 설정과 다릅니다. {path}")
    else:
        with path.open("x") as f:
            f.write(text)

base = Path("configs/zipformer/b0.toml").read_text()
base = re.sub(r"(?m)^num_threads = \d+$", f"num_threads = {threads}", base)
if penalty != "0":
    base = base.replace("[model]\n", f"[model]\nblank_penalty = {penalty}\n", 1)
if options[preset]:
    provider = config.parent / f"{preset}.conf"
    preserve(provider, options[preset])
    base = base.replace("[model]\n", f'[model]\ncpu_provider_config = "{provider}"\n', 1)
preserve(config, base)
PY
case "$mode" in
  replay)
    pacing=${7:?fast 또는 paced}
    if [[ "$dataset" == long10 ]]; then
      dataset=custom
      export B5_MANIFEST=$manifest
    fi
    B5_CONFIG="$cfg" B5_RUN_SUFFIX="-$clock-p$penalty-t$threads-$preset-$tag" \
      bash "$guard" compare "$dataset" b0 off "$pacing"
    ;;
  profile)
    seconds=${7:-0}
    trace=${8:-plain}
    path="$out/profile-$dataset-$clock-p$penalty-t$threads-$preset-$tag"
    if [[ -e $path || -e $path.launcher.log ]]; then
      printf '기존 실행과 시작 로그를 보존합니다. %s\n' "$path" >&2
      exit 1
    fi
    cmd=("$py" -B scripts/edge_asr.py tools profile-zipformer
         --config "$cfg" --manifest "$manifest" --output "$path" --warmup-s 2.5)
    if [[ $seconds != 0 ]]; then cmd+=(--seconds "$seconds"); fi
    lib="$root/runtimes/asr-comparison-20261127-01/ort-profile/libedge_asr_ort_trace.so"
    ort="$root/.venv/lib/python3.11/site-packages/sherpa_onnx/lib/libonnxruntime.so"
    prefix=(env)
    case "$trace" in
      plain) ;;
      ort|nodes)
        prefix+=("LD_PRELOAD=$lib" "EDGE_ASR_ORT_LIBRARY=$ort")
        cmd+=(--ort-hook "$lib")
        if [[ $trace == nodes ]]; then prefix+=("EDGE_ASR_ORT_NODE_PROFILE_PREFIX=$root/$path/node"); fi
        ;;
      pmu|sample)
        perf="$root/$out/diagnostics/perf-package/extracted/usr/bin/perf"
        libs="$root/$out/diagnostics/perf-package/extracted/usr/lib/aarch64-linux-gnu"
        prefix+=("LD_LIBRARY_PATH=$libs" "$perf")
        if [[ $trace == pmu ]]; then
          prefix+=(stat -x, -o "$path/pmu.csv" -e task-clock,context-switches,cpu-migrations,cycles,instructions,cache-references,cache-misses,L1-dcache-loads,L1-dcache-load-misses)
        else
          prefix+=(record -e cycles:u -F 199 -o "$path/perf.data")
        fi
        ;;
      *) exit 2 ;;
    esac
    if [[ -n ${B5_CPU_LIST:-} ]]; then prefix+=(taskset -c "$B5_CPU_LIST"); fi
    bash "$guard" guarded "$py" -B scripts/edge_asr.py tools thermal-run \
      --output "$path" --temperature-policy operational --skip-temperature-admission \
      --timeout-s 600 -- "${prefix[@]}" "${cmd[@]}" >"$path.launcher.log" 2>&1
    ;;
  *) exit 2 ;;
esac
