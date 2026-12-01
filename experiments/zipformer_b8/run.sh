#!/usr/bin/env bash
# B7의 1배속 확인과 잠근 B8 E0 입력을 기존 replay와 장비 가드로 실행한다.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
cap=${1:?CPU 상한}
penalty=${2:?0 또는 0.25}
format=${3:?raw 또는 kiwi}
mode=${4:?paced 또는 fast}
suite=${5:?E0 자료}
tag=${6:?실행 ID}
case "$tag" in *[!a-zA-Z0-9_-]*) exit 2 ;; esac
out=${B8_OUT:-results/optimization/zipformer-b8-20261201-01}
e0=data/evaluation/zipformer-e0-20261130-01
runtime=runtimes/zipformer-caption-kiwi-0.25/python
py=.venv/bin/python
config=configs/zipformer/cpu-efficient.toml
case "$penalty" in
  0) ;;
  0.25) config=configs/zipformer/cpu-efficient-blank025.toml ;;
  *) exit 2 ;;
esac
flags=(--trace-native)
case "$format:$mode" in
  raw:paced) ;;
  kiwi:paced) flags+=(--caption-runtime "$runtime") ;;
  raw:fast) flags+=(--fast) ;;
  *) exit 2 ;;
esac
gap=2
case "$suite" in
  paired) manifest=results/optimization/zipformer-b5-2-20261201-01/inputs/paced.jsonl ;;
  onset) manifest=results/optimization/zipformer-b6a-20261130-01/onset-audit.jsonl ;;
  smoke|text|natural-extra|pilot|seoul8|reading4) manifest=$e0/$suite.jsonl ;;
  holdout-seoul|holdout-cv) manifest=$e0/holdout-fixed.jsonl ;;
  long30|stress) manifest=$e0/$suite.jsonl; gap=0 ;;
  *) exit 2 ;;
esac
if [[ "$suite" == holdout-* || "$suite" == long30 || "$suite" == stress ]]; then
  "$py" -B - "$cap" "$format" "$mode" "$config" "$manifest" "$runtime" <<'PY'
import hashlib
import sys
import tomllib
from pathlib import Path

cap, display, mode, config_name, manifest_name, runtime = sys.argv[1:]
plan = tomllib.loads(Path("configs/zipformer/b8-validation.toml").read_text())
def sha(path):
    with open(path, "rb") as content:
        return hashlib.file_digest(content, "sha256").hexdigest()

if (
    int(cap) != plan["cpu_max_khz"]
    or (mode == "paced" and display != plan["caption"])
    or sha(config_name) != plan["profiles"][Path(config_name).stem]
    or sha("configs/zipformer/cpu-efficient.conf") != plan["cpu_options_sha256"]
    or any(sha(asset) != expected for asset, expected in plan["assets"].items())
    or sha(manifest_name) != plan["manifests"][Path(manifest_name).stem]
    or (display == "kiwi" and sha(Path(runtime) / "kiwipiepy_model/cong.mdl") != plan["weights_sha256"])
):
    raise ValueError("동결한 B8의 클럭·프로필·후처리·PCM 목록과 다릅니다.")
PY
fi
if [[ "$suite" == holdout-* ]]; then
  [[ $mode == paced ]]
  mkdir -p "$out/inputs"
  group="$out/inputs/$suite.jsonl"
  "$py" -B - "$manifest" "$group" "$suite" <<'PY'
import json
import sys
from pathlib import Path

source, target = map(Path, sys.argv[1:3])
seoul = sys.argv[3] == "holdout-seoul"
lines = source.read_text().splitlines(keepends=True)
rows = [row for row in lines if json.loads(row)["id"].startswith("seoul-") == seoul]
assert len(lines) == 49 and len(rows) == (13 if seoul else 36)
text = "".join(rows)
if target.exists():
    if target.read_text() != text:
        raise ValueError("기존 L4 그룹 목록의 내용이 다릅니다.")
else:
    with target.open("x") as log:
        log.write(text)
PY
  manifest=$group
fi
export B5_OUT=$out B5_CPU_MAX_KHZ=$cap
mkdir -p "$out"
path="$out/$suite-$cap-p$penalty-$format-$mode-$tag"
if [[ -e "$path" || -e "$path.launcher.log" ]]; then
    printf '기존 실행을 보존합니다. %s\n' "$path" >&2
    exit 1
fi
printf '%s %s\n' "$(date -Iseconds)" "$path"
bash experiments/zipformer_b5_1/run.sh guarded "$py" -B scripts/edge_asr.py tools thermal-run \
  --output "$path" --timeout-s 2100 --temperature-policy operational --skip-temperature-admission -- \
  "$py" -B scripts/edge_asr.py tools replay-asr --config "$config" --output "$path" \
  --manifest "$manifest" --gap-s "$gap" --warmup-manifest "$e0/pilot.jsonl" --warmup-max-s 2.5 \
  "${flags[@]}" > "$path.launcher.log" 2>&1
