#!/usr/bin/env bash
# 새 장비의 Studio 전용 환경만 관리한다.
set -euo pipefail
cd -- "$(dirname -- "$0")"
git rev-parse --verify HEAD >/dev/null || { echo 'git clone으로 받은 저장소가 필요합니다.' >&2; exit 1; }

env_dir=.venv-studio
py=$env_dir/bin/python
if [[ -L $env_dir || ( -e $env_dir && ! -f $env_dir/.edge-asr ) ]]; then
    echo '기존 .venv-studio를 보존합니다. 새 clone에서 설치하세요.' >&2
    exit 1
fi
if [[ ! -x $py ]] || ! "$py" -m pip --version >/dev/null 2>&1; then
    python=${PYTHON:-$(command -v python3.11 || command -v python3 || true)}
    if [[ -z $python ]] || ! "$python" -c 'import sys; sys.exit(not (3,11) <= sys.version_info[:2] <= (3,13))'; then
        echo 'Python 3.11~3.13이 필요합니다. PYTHON=/경로/python3.11 bash install.sh' >&2
        exit 1
    fi
    if [[ ! -e $env_dir ]]; then
        mkdir "$env_dir"
        touch "$env_dir/.edge-asr"
    fi
    "$(realpath "$(command -v "$python")")" -m venv "$env_dir" || {
        echo '해당 Python의 venv 패키지를 설치한 뒤 다시 실행하세요.' >&2
        exit 1
    }
fi
"$py" -m pip install -e '.[zipformer,kiwi]'
"$py" -m pip check
PYTHONPATH=src "$py" -m edge_asr.tools.data.studio_setup
echo '설치 완료. RP5에서 bash start.sh를 실행하세요.'
