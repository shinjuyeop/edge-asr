#!/usr/bin/env bash
# RP5 WAV 1배속. 새 실행마다 기존 클럭 가드가 원래 상태를 복원한다.
set -euo pipefail
out=${1:?새 실행 디렉터리}
manifest=${2:?검증할 목록}
gap=${3:?원음 사이 무음 초}
timeout=${4:?시작 및 종료 채점 포함 제한 초}
khz=${5:-1500000}
cpus=${6:-0-3}
threads=${7:-2}
memory=${8:-unlimited}
variant=${9:-candidate}
mode=${10:-paced}
[[ $(uname -m) == aarch64 ]]
grep -aq "Raspberry Pi 5" /proc/device-tree/model
[[ "$gap" =~ ^[02]$ && "$timeout" =~ ^[1-9][0-9]{1,4}$ && "$timeout" -le 14400 ]]
[[ "$cpus" == 0 || "$cpus" == 0-1 || "$cpus" == 0-3 ]]
[[ "$threads" == 1 || "$threads" == 2 ]]
[[ "$memory" == unlimited || "$memory" == 2G || "$memory" == 1536M || "$memory" == 1G ]]
[[ "$variant" == candidate || "$variant" == v12 ]]
[[ "$mode" == paced || "$mode" == trace || "$mode" == fast ]]
mkdir -p results/listener
exec 8>results/listener/inference.lock
flock -n 8
mkdir "$out"
py=.venv/bin/python
policy=/sys/devices/system/cpu/cpufreq/policy0
observe=
finish() {
  rc=$?
  if [[ -n "$observe" ]]; then kill "$observe" 2>/dev/null || true; wait "$observe" || true; fi
  cat "$policy"/scaling_{max_freq,governor} > "$out/restored.txt"
  echo "$rc" > "$out/exit.txt"
}
trap finish EXIT
git rev-parse HEAD > "$out/source-commit.txt"
replay=("$py" -B scripts/edge_asr.py tools replay-asr)
if [[ "$variant" == v12 ]]; then
  git rev-parse 'edge-asr-v1.2^{}' > "$out/replay-commit.txt"
  mkdir "$out/v12"
  git archive edge-asr-v1.2 src | tar -x -C "$out/v12"
  git show edge-asr-v1.2:configs/zipformer/cpu-efficient-blank025.toml |
    cmp - configs/zipformer/cpu-efficient-blank025.toml
  replay=(env "PYTHONPATH=$out/v12/src" "$py" -B -c '
from pathlib import Path
from edge_asr.replay import argument_parser, run

args = vars(argument_parser().parse_args())
paths = [args.pop(key).resolve() for key in ("config", "manifest", "output", "vad_model")]
result = run(Path.cwd(), *paths, **args)
raise SystemExit(result["status"] != "completed")
')
else
  cp "$out/source-commit.txt" "$out/replay-commit.txt"
fi
cat "$policy"/scaling_{max_freq,governor} > "$out/initial-clock.txt"
cat "$policy/scaling_available_frequencies" > "$out/available-khz.txt"
grep -Fxq "$khz" < <(tr ' ' '\n' < "$out/available-khz.txt")
vcgencmd get_throttled | tee "$out/initial-voltage.txt" | grep -q '=0x0$'
[[ $(findmnt -n -o SOURCE /) == /dev/nvme0n1p* ]]
smart=$(command -v smartctl || true)
if [[ -z "$smart" ]]; then
  for tool in /home/deepet/edge-asr-smart.*/usr/sbin/smartctl; do
    if [[ -x "$tool" ]]; then smart=$tool; break; fi
  done
fi
sudo -n "${smart:?NVMe SMART 도구 필요}" -a -j /dev/nvme0 > "$out/smart.json"
"$py" - "$out/smart.json" <<'PY'
import json,sys
s=json.load(open(sys.argv[1]))
h=s["nvme_smart_health_information_log"]
if not s["smart_status"]["passed"] or h["critical_warning"] or h["media_errors"]:
    raise SystemExit("NVMe SMART 오류")
PY
sha256sum -c experiments/zipformer_b16/model.sha256 > "$out/models.txt"
sha256sum "$manifest" > "$out/input.sha256"
sed "s/^num_threads = 2$/num_threads = $threads/" configs/zipformer/cpu-efficient-blank025.toml > "$out/model.toml"
scope=()
if [[ "$memory" != unlimited ]]; then
  scope=(systemd-run --user --scope --quiet -p "MemoryMax=$memory" -p MemorySwapMax=0)
  "${scope[@]}" bash -ec '
    limit=$(sed -n "s/^0:://p" /proc/self/cgroup)
    test "$(cat "/sys/fs/cgroup$limit/memory.max")" = "$1"
    test "$(cat "/sys/fs/cgroup$limit/memory.swap.max")" = 0
  ' bash "$(numfmt --from=iec "$memory")"
fi
flags=(--caption-partial 0.28 --compact-caption-log --compact-decoder-log
       --caption-runtime runtimes/zipformer-caption-kiwi-0.25/python)
case "$mode" in
  trace) flags+=(--trace-native) ;;
  fast) flags=(--fast --trace-native) ;;
esac
printf '%s\n' "$khz $cpus $threads $memory" > "$out/resources.txt"
PYTHONPATH=src "$py" -B experiments/zipformer_b10b/sample_pss.py "$out/run" "$out/pss.jsonl" \
  --pmic --system-cpu --process-scope --timeout-s "$((timeout + 330))" 8>&- &
observe=$!
B5_OUT="$out" B5_CPU_MAX_KHZ="$khz" bash experiments/zipformer_b5_1/run.sh guarded \
  "$py" -B scripts/edge_asr.py tools thermal-run --output "$out/run" --timeout-s "$timeout" \
  --temperature-policy sustained -- "${scope[@]}" taskset -c "$cpus" \
  "${replay[@]}" --config "$out/model.toml" --manifest "$manifest" \
  --gap-s "$gap" --input-chunk-ms 80 --warmup-manifest data/evaluation/zipformer-e0-20261130-01/pilot.jsonl \
  --warmup-max-s 2.5 --native-result-on-decode "${flags[@]}" --output "$out/run"
vcgencmd get_throttled > "$out/final-voltage.txt"
test -s "$out/pss.jsonl"
cmp "$out/initial-clock.txt" <(cat "$policy"/scaling_{max_freq,governor})
"$py" - "$out/run/worker.json" "$out/pss.jsonl" "$cpus" "$memory" "$mode" <<'PYCHECK'
import json, sys
w = json.load(open(sys.argv[1]))
t = w["telemetry"]
allowed = {"0": [0], "0-1": [0,1], "0-3": [0,1,2,3]}[sys.argv[3]]
limit = {"unlimited":None,"2G":2*1024**3,"1536M":1536*1024**2,"1G":1024**3}[sys.argv[4]]
samples = [json.loads(line) for line in open(sys.argv[2])]
start = t["t0_monotonic_ns"] / 1e9
end = start + t["replay_elapsed_s"]
if sys.argv[5] != "fast" and not any(start <= s["monotonic_s"] <= end for s in samples):
    raise SystemExit("실제 입력 중 PSS 표본 없음")
for s in samples:
    if s.get("allowed_cpus") != allowed or (limit and (s.get("memory.max") != str(limit)
            or s.get("memory.swap.max") != "0")):
        raise SystemExit("요청한 CPU/memory scope 미확인")
input_lost = (t["planned_chunks"] != t["processed_chunks"] if sys.argv[5] == "fast"
    else t["dropped_chunks"] or t["backlog"]["end_audio_s"])
if (w["status"] != "completed" or not w["pipeline"]["complete"] or not t["complete"]
    or input_lost or w["failed_calls"] or w["cancelled_calls"]
    or w["final_count"] != len(w["segments"])):
    raise SystemExit("장시간 실행 완료 조건 미달")
PYCHECK
