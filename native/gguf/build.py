"""고정 llama.cpp CPU 빌드에 작은 Qwen C ABI를 연결한다. 기존 패키지는 변경하지 않는다."""

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from edge_asr.artifacts import digest

COMMIT = "7d7f0287530bc8981690f361d8c1627dbae1c99a"


def build(
    source,
    engine_build,
    output,
    *,
    profile_operators=False,
    trace_tokens=False,
    kleidiai=False,
    capture_boundaries=False,
    mixed_prefill=False,
):
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    if (
        head != COMMIT
        or subprocess.check_output(["git", "status", "--porcelain"], cwd=source).strip()
    ):
        raise ValueError("고정된 깨끗한 llama.cpp 체크아웃이 필요합니다.")
    cache = (engine_build / "CMakeCache.txt").read_text()
    for value in (
        "GGML_NATIVE:BOOL=ON",
        "GGML_CUDA:BOOL=OFF",
        "GGML_VULKAN:BOOL=OFF",
        "GGML_CPU_KLEIDIAI:BOOL=" + ("ON" if kleidiai else "OFF"),
    ):
        if value not in cache:
            raise ValueError(f"초기 CPU 비교의 빌드 옵션이 다릅니다: {value}")
    output.mkdir(parents=True, exist_ok=False)
    cpp = Path(__file__).with_name("bridge.cpp").resolve()
    library = output / "libedge_asr_gguf.so"
    command = [
        "g++",
        "-std=c++17",
        "-O2",
        "-fPIC",
        "-shared",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-I",
        str(source / "include"),
        "-I",
        str(source / "ggml/include"),
        "-I",
        str(source / "tools/mtmd"),
        "-I",
        str(source / "vendor/nlohmann"),
        str(cpp),
        "-L",
        str(engine_build / "bin"),
        "-Wl,-rpath," + str(engine_build / "bin"),
        "-lllama",
        "-lmtmd",
        "-lggml",
        "-lggml-base",
        "-pthread",
        "-o",
        str(library),
    ]
    if mixed_prefill:
        command.insert(1, "-DEDGE_ASR_MIXED_PREFILL")
    if capture_boundaries:
        if not profile_operators:
            raise ValueError("경계 텐서 검산에는 --profile-operators가 필요합니다.")
        command.insert(1, "-DEDGE_ASR_QWEN_BOUNDARIES")
    if profile_operators:
        command.insert(1, "-DEDGE_ASR_PROFILE_OPERATORS")
    if trace_tokens:
        command.insert(1, "-DEDGE_ASR_TRACE_TOKENS")
    result = subprocess.run(command, capture_output=True, text=True)
    receipt = {
        "llama_commit": head,
        "machine": platform.machine(),
        "command": command,
        "compiler": subprocess.check_output(["g++", "--version"], text=True),
        "bridge_source_sha256": digest(cpp),
        "prefix_cache_source_sha256": digest(cpp.with_name("prefix_cache.h")),
        "audio_window_source_sha256": digest(cpp.with_name("audio_window_cache.h")),
        "final_audio_prepare_source_sha256": digest(cpp.with_name("final_audio_prepare.h")),
        "token_draft_source_sha256": digest(cpp.with_name("token_draft.h")),
        "features": [
            "token_callback_v1",
            "split_threads_v1",
            "text_prefix_cache_v1",
            "partial_audio_window_v1",
            "partial_audio_window_ms_v1",
            "token_draft_v1",
            "final_audio_prepare_v1",
        ],
        "cmake_cache_sha256": digest(engine_build / "CMakeCache.txt"),
        "engine_libraries": {p.name: digest(p) for p in (engine_build / "bin").glob("*.so")},
        "library_sha256": digest(library) if result.returncode == 0 else None,
        "exit_code": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "cpu_configuration": "native CPU, GPU OFF, KleidiAI "
        + ("ON" if kleidiai else "OFF")
        + ", thread count supplied per model",
        "cpu_build_options": {
            name: next(
                (
                    line.split("=", 1)[1]
                    for line in cache.splitlines()
                    if line.startswith(name + ":BOOL=")
                ),
                None,
            )
            for name in ("GGML_CPU_KLEIDIAI", "GGML_CPU_REPACK", "GGML_OPENMP")
        },
    }
    if mixed_prefill:
        receipt["features"].append("mixed_audio_suffix_prefill_v1")
    if profile_operators:
        receipt["features"].append("operator_profile_v1")
        receipt["operator_profile_source_sha256"] = digest(cpp.with_name("operator_profile.h"))
    if capture_boundaries:
        receipt["features"].append("qwen_boundary_capture_v1")
        receipt["boundary_source_sha256"] = digest(cpp.with_name("qwen_boundary_dump.h"))
    if trace_tokens:
        receipt["features"].append("token_trace_v1")
        receipt["token_trace_source_sha256"] = digest(cpp.with_name("token_trace.h"))
    (output / "build.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    if result.returncode:
        raise RuntimeError(result.stderr)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--engine-build", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--capture-boundaries", action="store_true", help="고정 Qwen 경계 검산 빌드"
    )
    parser.add_argument("--profile-operators", action="store_true", help="별도 연산 진단 빌드")
    parser.add_argument(
        "--trace-tokens", action="store_true", help="별도 토큰 선택 logits 진단 빌드"
    )
    parser.add_argument("--kleidiai", action="store_true", help="명시적인 KleidiAI ON 엔진 비교")
    parser.add_argument(
        "--mixed-prefill", action="store_true", help="음성·텍스트 suffix 결합 실험 빌드"
    )
    args = parser.parse_args()
    build(
        args.source.resolve(),
        args.engine_build.resolve(),
        args.output.resolve(),
        profile_operators=args.profile_operators,
        trace_tokens=args.trace_tokens,
        capture_boundaries=args.capture_boundaries,
        kleidiai=args.kleidiai,
        mixed_prefill=args.mixed_prefill,
    )


if __name__ == "__main__":
    main()
