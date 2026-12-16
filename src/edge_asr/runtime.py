"""런타임 정보·외부 제한·native 진단 수집. 조회만으로 추론 라이브러리를 import하지 않는다."""

import os
import platform
import re
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from importlib import import_module
from importlib.metadata import PackageNotFoundError, distributions, version

from edge_asr import __version__


class InferenceCancelled(Exception):
    """명시적 우선순위 정책이 협력적으로 중단한 추론. 모델 실패와 별도 집계한다."""


def source_commit(root=None):
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def source_dirty(root=None):
    return bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root).strip())


def source_revision(root):
    """실험 기록에 사용하는 Git 상태. 조회가 필수인 실행은 오류를 그대로 전달한다."""
    return {"source_commit": source_commit(root), "source_dirty": source_dirty(root)}


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def runtime_info(*, probe=False):
    info = {
        "sherpa_package_version": package_version("sherpa-onnx"),
        "sherpa_core_package_version": package_version("sherpa-onnx-core"),
        "python_onnxruntime_package_version": package_version("onnxruntime"),
        "sherpa_native_onnxruntime_version": None,
        "native_version_source": "sherpa_onnx.onnxruntime_version",
        "status": "not_imported",
        "reason": "선택 런타임을 아직 import하지 않았습니다.",
    }
    module = sys.modules.get("sherpa_onnx")
    if module is None and probe:
        try:
            module = import_module("sherpa_onnx")
        except Exception as error:
            info.update(status="unavailable", reason=f"{type(error).__name__}: {error}")
            return info
    if module is not None:
        try:
            native = getattr(module, "onnxruntime_version", None)
            native = native() if callable(native) else native
            if not isinstance(native, str) or not native.strip():
                info.update(
                    status="native_version_unavailable",
                    reason="네이티브 ORT 버전 문자열을 제공하지 않는 런타임입니다.",
                )
            else:
                info.update(
                    sherpa_native_onnxruntime_version=native, status="available", reason=None
                )
        except Exception as error:
            info.update(
                status="native_version_unavailable", reason=f"{type(error).__name__}: {error}"
            )
    return info


def environment() -> dict:
    return {
        "edge_asr": __version__,
        "python": sys.version,
        "executable": sys.executable,
        "machine": platform.machine(),
        "platform": platform.platform(),
        "runtime": runtime_info(),
        "thread_environment": {
            name: os.environ.get(name)
            for name in (
                "OMP_WAIT_POLICY",
                "OMP_NUM_THREADS",
                "OMP_DYNAMIC",
                "OMP_PROC_BIND",
                "OMP_PLACES",
                "GOMP_SPINCOUNT",
                "KMP_BLOCKTIME",
                "OPENBLAS_NUM_THREADS",
            )
        },
        "packages": sorted(
            [{"name": d.metadata["Name"], "version": d.version} for d in distributions()],
            key=lambda row: row["name"] or "",
        ),
    }


def limits_verified(text):
    """동시 실행 프로브의 프로세스별 4GiB 주소 공간 제한을 확인한다."""
    return bool(re.search(r"Max address space\s+4294967296\s+4294967296\s+bytes", text))


@contextmanager
def capture_native_stderr(metadata):
    """순차 native 호출의 fd2를 복원하고 성공/예외 모두 진단을 원시와 console에 남긴다."""
    with tempfile.TemporaryFile() as capture:
        original = os.dup(2)
        try:
            os.dup2(capture.fileno(), 2)
            yield
        finally:
            os.dup2(original, 2)
            os.close(original)
            capture.seek(0)
            stderr = capture.read().decode("utf-8", errors="replace")
            metadata["native_stderr"] = stderr
            if stderr:
                with os.fdopen(os.dup(2), "w", encoding="utf-8") as log:
                    log.write(stderr)
