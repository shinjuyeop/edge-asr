# B11 · 연속 FFN과 스트리밍 스택 비교

V1.1에 사용하는 RP5 ORT 1.28.2의 최적화 그래프와 배포 INT8 ONNX에서 연산 경계를 추출합니다. 모델·가중치와 배포 패키지는 기존 경로에 둡니다.

- `graphs.py`는 Stack 4의 FFN2·FFN3에서 최대 활성 두 행의 FFN 8개를 뽑습니다. 실제 두 투영과 SwooshL을 한 호출 경계에서 비교합니다. ncnn 변환 검사는 융합 이전의 원래 ONNX를 사용합니다.
- `stack.cc`는 전체 Encoder에서 같은 청크의 중간 활성과 마스크를 읽습니다. 세 스택은 각각 이전 청크의 자체 cache를 전달합니다. 경계 활성, processed length, 캐시 30개를 전체 Encoder의 값과 비트로 비교합니다. 비교 대상은 ONNX와 미리 할당한 분리 입출력 버퍼, 같은 ORT의 직렬화된 ORT 형식입니다. 타이밍은 중간 경계의 view와 상태 전달을 포함합니다. PMU와 독립 메모리 결과를 얻는 FFN 시험과 범위가 다릅니다.
- `ffn.cc`는 ORT와 XNNPACK의 W8A8 투영 2개를 비교합니다. XNNPACK 경로는 B10-C의 활성 양자화를 사용하고, signed 행으로 바꾸는 비용과 ORT SwooshL 호출·출력 전달도 잽니다. XNNPACK은 하나의 입력 scale·zero point를 두 행에 전달합니다. 같은 가중치 반복과 실제 FFN 8개 순환을 분리합니다.
- `run.sh`는 배포 ORT의 SHA-256을 기록합니다. 2스레드, 1.5GHz 상한에서 무계측 반복과 별도 Cortex-A76 PMU를 수집합니다. 모든 구성의 반복에서 워밍업이 동일합니다. 비교 스택의 ORT 파일은 생성한 장비에서 사용합니다.

## ARM 실험 자산 준비

`assets`는 새 절대 경로, `xnn_src`는 XNNPACK `52e8722da7b03247613d52664dfc43346352b193` 소스, `xnn_build`는 새 빌드 경로입니다. `ort_headers`는 배포 ORT 1.28.2 C API 헤더 경로입니다. `onnx_python`은 기존 ONNX 진단 환경, `stock`은 RP5에서 저장한 최적화 Encoder, `original`은 320ms 배포 Encoder입니다. `b10c_rp5`는 B10-C RP5 원시 결과의 Host 회수 경로입니다.

```bash
mkdir "$assets"
PYTHONPATH=src "$onnx_python" -B -m experiments.zipformer_b11.graphs \
  "$stock" "$original" "$assets/graphs"
cp -r "$b10c_rp5/features" "$assets/features"
cp "$b10c_rp5/taps/swoosh-l.f32" "$assets/features/b10c-swoosh-l.f32"
cmake -S "$xnn_src" -B "$xnn_build" -G Ninja \
  -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
  -DCMAKE_C_COMPILER=aarch64-linux-gnu-gcc -DCMAKE_CXX_COMPILER=aarch64-linux-gnu-g++ \
  -DCMAKE_ASM_COMPILER=aarch64-linux-gnu-gcc -DCMAKE_BUILD_TYPE=Release \
  -DXNNPACK_BUILD_TESTS=OFF -DXNNPACK_BUILD_BENCHMARKS=OFF \
  -DXNNPACK_LIBRARY_TYPE=static -DXNNPACK_ENABLE_KLEIDIAI=OFF
cmake --build "$xnn_build" --parallel 8
flags=(-std=c++17 -O3 -mcpu=cortex-a76 -ffp-contract=off -I"$ort_headers" -Wall -Wextra -Werror)
aarch64-linux-gnu-g++ "${flags[@]}" experiments/zipformer_b11/stack.cc -ldl -o "$assets/stack"
aarch64-linux-gnu-g++ "${flags[@]}" -I"$xnn_src/include" -I"$xnn_build/pthreadpool-source/include" \
  experiments/zipformer_b11/ffn.cc experiments/zipformer_b10c/kernels.cc -Wl,--start-group \
  "$xnn_build"/lib{XNNPACK,xnnpack-microkernels-prod}.a \
  "$xnn_build"/cpuinfo/libcpuinfo.a "$xnn_build"/pthreadpool/libpthreadpool.a \
  -Wl,--end-group -ldl -pthread -o "$assets/ffn"
(cd "$assets" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum) > "$assets/SHA256SUMS"
```

RP5에 실험 소스와 자산을 동기화한 뒤 실행합니다. `perf_usr`는 이전 진단에서 사용한 ARM perf 패키지의 `usr` 디렉터리입니다. 새 폴더 `raw_out`에 기록하여 Host에서 상대 경로별 SHA-256을 대조합니다.

```bash
bash experiments/zipformer_b11/run.sh "$assets" "$raw_out" "$perf_usr"
```

변환 호환성은 격리한 작업 폴더에서 pnnx 20261020으로 `pnnx original.onnx 'inputshape=[2,1,768]'`를 실행하고 출력 param의 두 양자화 투영을 확인합니다. ncnn 20261020의 `ncnnoptimize original.ncnn.param original.ncnn.bin checked.ncnn.param checked.ncnn.bin 0` 로그에서 로드 오류도 확인합니다. 종료 코드와 별도로 로그 및 생성 그래프를 보존합니다.

## Host 호환성 검사와 보고서

게시자 체크포인트와 배포된 투영의 대응은 CPU PyTorch 환경에서 확인합니다. ExecuTorch 실험에는 별도 경로에 설치한 ExecuTorch 1.4.0, torchao 0.18.0, flatbuffers, tabulate, ruamel.yaml을 사용합니다. 운영 가상환경과 분리합니다. 기존 Python이 공용 라이브러리를 내장한 배포판이면 해당 Python의 LIBDIR을 실험 실행에만 연결합니다.

```bash
PYTHONPATH=src "$torch_python" -B -m experiments.zipformer_b11.checkpoint \
  "$checkpoint" "$assets/graphs/ffn-0" "$taps/ffn-0-x.f32"
PYTHONPATH="src:$et_overlay" "$torch_python" -B -m experiments.zipformer_b11.executorch_probe \
  "$checkpoint" "$taps" "$new_pte"
```

Per-channel PT2E는 새 PTE 경로와 함께 `--per-channel`을 지정합니다. Host 호환성 결과에서 내보내기 상태, delegate, fallback, 배포 ORT의 RP5 출력과 같은 활성의 수치 차이를 확인합니다. RP5 지연·자원은 별도 C++ 실측을 사용합니다.

회수 폴더 `archive`에는 RP5 원시 결과와 검증 목록, Host 변환 결과와 가중치·생성 그래프를 둡니다. `role_trace`는 ORT API 호출을 켠 별도 5초 원시 실행의 SHA-256 검증 폴더입니다. 기준의 1·3·5초 고속 반복에는 ORT hook을 사용하지 않습니다.

```bash
PYTHONPATH=src .venv/bin/python -B -m experiments.zipformer_b11.report "$archive" \
  --engine-run engines-02 --ort-role-trace "$role_trace" \
  --live-archive "$studio_archive" \
  --executorch-result "$archive/host/executorch-tensor.json" \
  --executorch-result "$archive/host/executorch-channel.json"
```
