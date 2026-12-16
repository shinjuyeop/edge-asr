"""Studio 시작 전 로컬 서비스와 RP5 워커의 실행 조건을 읽기 전용으로 점검한다."""

import platform
import shutil
import socket
import subprocess
import sys
import tomllib
from pathlib import Path

from edge_asr import __version__, thermal
from edge_asr.runtime import package_version, source_dirty

BOARD = Path("/proc/device-tree/model")
POLICY = Path("/sys/devices/system/cpu/cpufreq/policy0")


def check_packages(root):
    extras = tomllib.loads((root / "pyproject.toml").read_text())["project"][
        "optional-dependencies"
    ]
    versions = []
    for entry in extras["zipformer"] + extras["kiwi"]:
        name, expected = entry.split("==")
        actual = package_version(name)
        if actual != expected:
            raise RuntimeError(
                f"{name} {expected} 필요, 현재 {actual or '미설치'}. bash install.sh 실행"
            )
        versions.append(f"{name} {actual}")
    print(f"Edge ASR {__version__} · Python {platform.python_version()} · {platform.machine()}")
    print(" · ".join(versions))


def check_port():
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", 8765))
        except OSError as error:
            raise RuntimeError(
                f"127.0.0.1:8765 사용 불가 ({error}). 기존 Studio 또는 SSH 터널을 확인하세요."
            ) from error


def check_board(*, required):
    if not BOARD.is_file() or "Raspberry Pi 5" not in BOARD.read_text():
        if required:
            raise RuntimeError("Raspberry Pi 5를 찾지 못했습니다. RP5에서 검사하세요.")
        print("Host 검사만 통과했습니다. 라이브·마이크는 RP5에서 실행하세요.")
        return
    if source_dirty():
        message = "작업 폴더에 변경 사항이 있어 추론을 실행할 수 없습니다. git status를 확인하세요."
        if required:
            raise RuntimeError(message)
        print(message)
    if platform.machine() != "aarch64" or sys.maxsize <= 2**32:
        raise RuntimeError("RP5의 64비트 OS와 Python이 필요합니다.")
    missing = [
        cmd
        for cmd in ("timeout", "prlimit", "flock", "vcgencmd", "sudo", "tee")
        if not shutil.which(cmd)
    ]
    if missing:
        raise RuntimeError(f"RP5 실행에 필요한 명령 누락 · {', '.join(missing)}")
    row = thermal.sample()
    reason = thermal.rejection(row, row.get("history_limits") or 0, allow_thermal_limits=True)
    if reason:
        raise RuntimeError(f"RP5 전원과 열 계측을 확인하세요 ({reason}).")
    if "1500000" not in (POLICY / "scaling_available_frequencies").read_text().split():
        raise RuntimeError("RP5에서 1.5GHz CPU 상한을 지원하지 않습니다.")
    result = subprocess.run(
        ["sudo", "-n", "-l", "tee", str(POLICY / "scaling_max_freq")],
        capture_output=True,
        timeout=5,
    )
    if result.returncode:
        raise RuntimeError("CPU 상한 변경용 sudo 권한을 조회할 수 없습니다.")
    print(f"RP5 · 온도 {row['temperature_mc'] / 1000:.1f}°C · 1.5GHz 지원 · sudo 권한 목록 확인")
    if not shutil.which("arecord"):
        print("USB 마이크를 쓰려면 alsa-utils를 설치하세요.")


def check_startup(*, require_rp5):
    if subprocess.run(["git", "rev-parse", "--verify", "HEAD"], capture_output=True).returncode:
        raise RuntimeError("git clone으로 받은 작업 폴더가 필요합니다.")
    check_port()
    print("Git 커밋 확인 · 127.0.0.1:8765 사용 가능")
    check_board(required=require_rp5)
