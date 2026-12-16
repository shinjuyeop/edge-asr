#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
mode=--check
case "${1:-}" in
    --help|-h)
        echo '사용법: bash start.sh [--check | --check-rp5]'
        echo '옵션 없이 Studio 실행, --check 설치 진단, --check-rp5 장비까지 필수 검사'
        exit 0 ;;
    ""|--check) ;;
    --check-rp5) mode=--check-rp5 ;;
    *) echo '지원하지 않는 옵션입니다. bash start.sh --help' >&2; exit 2 ;;
esac
if (( $# > 1 )); then
    echo '옵션은 하나만 지정하세요. bash start.sh --help' >&2
    exit 2
fi
py=.venv-studio/bin/python
if [[ ! -x $py || ! -f .venv-studio/.edge-asr ]]; then
    echo '먼저 bash install.sh를 실행하세요.' >&2
    exit 1
fi
export PYTHONPATH=src
export PYTHONDONTWRITEBYTECODE=1
"$py" -m edge_asr.tools.data.studio_setup "$mode"
if (( $# )); then exit 0; fi
echo '청취·라이브 화면 http://127.0.0.1:8765/#listener'
exec "$py" scripts/edge_asr.py tools listen-asr --port 8765 \
    --collection configs/zipformer/quickstart.toml
