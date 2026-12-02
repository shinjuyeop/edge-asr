# B10-B Encoder 상태 이동과 자막 지속 대조

RP5에서 V1의 Encoder·Decoder·Joiner·토큰 파일, Greedy 0.25, 320ms 청크, 100ms 공급, 2스레드, ORT 스핀 대기 비활성화를 고정합니다. 실험 중 CPU 상한은 1.5GHz입니다. E0 개발 자료의 고속 진단과 실제 1배속 측정을 다른 실행 ID에 저장합니다.

## 실시간 띄어쓰기와 메모리

RP5 저장소 루트에서 다른 평가와 라이브 세션을 종료하고 실행합니다. 두 실행은 기록 형식까지 같으며 S0의 확정 전용 표시와 S1의 0.5초 부분 띄어쓰기만 다릅니다. 원음은 B8과 같은 E0 `stress` 30분 28초입니다. `smaps_rollup`을 10초마다 별도 프로세스에서 읽습니다. S0가 끝나면 S1의 시작 온도가 S0 시작보다 1°C 이내를 목표로 최대 15분 기다립니다. 실행 영수증에서 실제 시작 온도와 종료 상태를 확인합니다. 클럭과 governor는 기존 가드가 복원합니다.

```bash
B10_OUT=results/optimization/<새-실험-ID> bash experiments/zipformer_b10b/run-sustained.sh
```

S1의 `captions.jsonl`을 기존 전체 자막 형식으로 먼저 보존합니다. 전체 기록과 접두부 참조는 `run-small.sh`의 별도 1배속 대조 및 회수한 S1의 저장 이벤트 재인코딩으로 검산합니다. `jobs.jsonl`의 원전사, 음향 좌표와 발행 시각, 최종 JSONL의 확정 행은 공통입니다.

## Encoder 소유권과 비용

sherpa-onnx v2.0.1의 커밋 `af2d8d81dbfa61c4cea4c568da78f3982edca005`를 별도 경로에 준비합니다. 이 디렉터리에 두 패치를 순서대로 적용하고 헤더를 `sherpa-onnx/csrc/`에 복사합니다. Release CMake 빌드에서 Python만 활성화하고 TTS, C API, binary, tests, check, GPU 및 PortAudio를 끕니다. `_sherpa_onnx` 타깃을 해당 장비의 Python 3.11 헤더 및 ORT ARM64 1.28.2로 빌드합니다. ARM64 외부 빌드에서는 `CMAKE_SYSTEM_PROCESSOR=aarch64`를 지정하고 대상 Python 헤더를 `PYTHON_INCLUDE_DIR`로 전달합니다. 적용 전 원본 소스를 남기고 생성한 확장과 보드 ORT의 SHA-256을 기록합니다. [Zipformer2 원본 소스](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.1/sherpa-onnx/csrc/online-zipformer2-transducer-model.cc)

같은 확장에서 `EDGE_ASR_MOVE_ZIPFORMER_CACHE=0`은 기존 복제를, `1`은 단일 Zipformer2의 상태 소유권 이전을 사용합니다. Encoder 호출은 동기이며 입력과 출력 메모리를 공유하지 않습니다. 기능·토큰 대조가 먼저 실행됩니다. 계측 없는 `clone → move → move → clone` 다음에만 cache CPU/벽시계와 ORT 호출 계측을 사용합니다. 측정한 복사 바이트는 대상 텐서의 실제 복사 요청 크기입니다. 물리 버스 트래픽과 ORT 내부의 텐서 생명주기는 별도 범위입니다.

준비한 ARM 자산은 **새 결과 폴더** 아래 저장합니다. `extension.so`는 위 Python 확장입니다. `matmul-bench`는 `matmul-bench.cc`를 C++17과 ARM64 ORT 헤더로, `-O3 -ldl`로 빌드합니다. 이 도구는 설치된 ORT를 로드합니다. 대표 연산은 Host의 ONNX 환경에서 같은 V1 Encoder와 B6-B의 실제 ARM ORT 노드 trace로 추출합니다. stack 대응에는 B10-A의 최적화 그래프 구조 JSON을 사용합니다.

```bash
PYTHONPATH=src python -m experiments.zipformer_b10b.matmul_shapes \
  "$arm_trace" "$graph_inspection" --optimized "$encoder" --output "$assets/matmul-probes" \
  > "$shape_report"
B10_OUT="$run" bash experiments/zipformer_b10b/run-small.sh "$assets"
```

보드에서는 확장 모듈을 설치하지 않고 `overlay.py`가 생성한 실험 전용 Python 경로에서만 사용합니다. 기본 wheel과 실험 확장의 L0 원전사·토큰이 같을 때만 이어서 평가합니다. 1·3·5초 입력 처리 시간은 워밍업 이후부터 마지막 확정까지의 고속 처리입니다. 자막 표시 지연은 같은 93초 원음을 실제 1배속으로 공급한 별도 기록을 사용합니다.

기본 대조에서 원전사 동등성과 처리 시간 절약을 확인한 경우 별도 결과 폴더에 `run-expanded.sh`로 L3 CV24와 L2 `long5`를 고속 대조합니다. 첫 인자는 L0에 사용한 `overlay-arm` 디렉터리의 절대 경로입니다. 마지막 `long5` 진단은 실험용 확장을 제외한 별도 프로세스에서 Python `tracemalloc`과 glibc `mallinfo2`를 함께 표본화합니다. 살아 있는 Python 할당은 glibc의 영역과 겹칠 수 있습니다. ORT arena와 Kiwi 내부 할당은 이 진단에서 직접 귀속할 수 없습니다. 계측한 실행의 속도는 운영 속도 비교에서 제외합니다.

## 회수와 분석

보드의 완료 경로에서 상대 파일 목록과 SHA-256을 생성한 뒤 Host에 복사해 `sha256sum -c`로 대조합니다. 보드의 Python 패키지 링크가 들어 있는 `overlay-arm`은 재현용 원시 기록에 포함할 필요가 없습니다. 같은 실행 안의 실제 PCM, 환경 영수증, 원시 이벤트, 토큰, PSS·온도, 부가 계측과 실패 기록은 함께 보존합니다.

```bash
PYTHONPATH=src .venv/bin/python -B -m experiments.zipformer_b10b.report "$recovered" > "$summary"
```
