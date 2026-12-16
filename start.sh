#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
py=.venv-studio/bin/python
if [[ ! -x $py || ! -f .venv-studio/.edge-asr ]]; then
    echo '먼저 bash install.sh를 실행하세요.' >&2
    exit 1
fi
export PYTHONPATH=src
"$py" -m edge_asr.tools.data.studio_setup --check

# 라이브 워커가 사용하는 클럭 가드와 열 계측을 변경 없이 점검한다.
freq=/sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq
if ! grep -q 'Raspberry Pi 5' /proc/device-tree/model 2>/dev/null; then
    echo 'RP5를 찾지 못했습니다. 이 장비에서는 Studio 화면만 확인하세요.' >&2
elif ! vcgencmd get_throttled || ! grep -qw 1500000 "${freq%/*}/scaling_available_frequencies" ||
     ! sudo -n -l tee "$freq" >/dev/null; then
    echo 'RP5 열 계측·1.5GHz 상한·sudo 권한을 확인하세요. docs/guides/setup.md 참고' >&2
    exit 1
fi
echo '청취·라이브 화면 http://127.0.0.1:8765/#listener'
exec "$py" scripts/edge_asr.py tools listen-asr --port 8765 \
    --collection configs/zipformer/quickstart.toml
