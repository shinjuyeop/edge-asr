#!/usr/bin/env bash
# RP5의 기존 격리 HailoRT 4.23.0과 ORT API 28 헤더로 B6-A custom op 라이브러리를 빌드한다.
set -euo pipefail
out=${1:?output shared object}
sdk=$PWD/runtimes/qwen3-opt/hailo8l-q8-20261120-01/device/unpack/usr
inc=$PWD/runtimes/qwen3-opt/ort-trace-20261109-01/include
g++ -std=c++17 -Wall -Wextra -Werror -O3 -fPIC -shared \
    -isystem "$sdk/include" -I"$inc" experiments/zipformer_b6a/hybrid_b6a.cc \
    -L"$sdk/lib" -l:libhailort.so.4.23.0 -Wl,-rpath,"$sdk/lib" \
    -Wl,--version-script=native/ort_trace/ort_trace.map -ldl -pthread -o "$out"
