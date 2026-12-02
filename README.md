# Raspberry Pi 5 한국어 실시간 자막

Raspberry Pi 5(RP5)에서 한국어 음성을 받아 부분 자막을 갱신하고 발화가 끝나면 확정합니다. 주력 모델은 **한국어 Zipformer 174M INT8**입니다. 16kHz 모노 음성을 100ms씩 공급하고, CPU에서 320ms 증분 추론을 수행하며 encoder 상태를 이어 갑니다. WAV 1배속 입력으로 문자 오류와 자막 대기 시간을 함께 측정합니다.

## V1 운영과 평가

**V1 운영 구성은 CPU Efficient Greedy 0.25 · 2스레드 · ORT 스핀 대기 비활성화 · 1.5GHz 상한**입니다. 확정 자막은 Kiwi로 표기를 개선하고 원전사를 보존합니다. B8 독립 49개에서 CER 7.74%, 30분 28초 실제 1배속에서 CPU 점유율 9.43%, Decode p95 69.79ms, 최고 68.3°C를 기록했습니다. 열 제한·드롭·실패·확정 유실은 0건입니다. [설치](docs/guides/setup.md) · [배포 명령](docs/guides/zipformer.md#b8-운영-실행) · [B8 실측](results/summaries/zipformer-b8-20261201.md)

**[Benchmark Studio](http://127.0.0.1:8765)**에서 CPU Efficient의 실제 추론과 Qwen·Zipformer·Hailo·Hybrid의 저장 실측을 확인합니다. 성능 비교에서 동일한 PCM의 실행 두 개를 선택하면 원음 한 번에 두 자막을 실제 발행 시각으로 볼 수 있습니다. [실행·색인·청취 방법](docs/guides/listener.md)

Zipformer 후보 검증은 저장 이벤트, 고속 스트리밍, 실제 1배속 중 목적에 맞는 실행을 선택합니다. [E0 평가 절차](docs/guides/zipformer-e0.md)

Qwen3-ASR T·P8과 Hailo-8L의 CNN 가속 결과는 비교 기준입니다. 모델과 NPU 배포 경로는 한국어 모델 비교 기록에서 확인할 수 있습니다. [T·P8 원음별 비교](results/summaries/optimization/boundary-20261124.md) · [한국어 ASR 모델 실측](results/summaries/asr-rp5-model-comparison-20261127.md)

## 주요 경로

자주 사용하는 경로만 표시했습니다. 캐시·빌드·대용량 자산과 이전 실험의 세부 목록은 생략합니다.

```text
edge-asr/
├── benchmarks/                  입력 목록 명세
├── configs/                     모델 설정·청취 프로필
│   ├── model_comparison/        한국어 ASR 엔진 비교 설정
│   ├── quantization/            양자화 비교 설정
│   ├── zipformer/               CPU 기준·운영 검증·Hailo 연구 설정
│   ├── gguf_realtime.toml       Qwen CPU 회귀 기준
│   ├── listener_hailo_boundary.toml
│   ├── listener_hailo_continuity.toml
│   ├── listener_zipformer_b0.toml
│   ├── listener_zipformer_cpu_efficient.toml
│   └── listener_zipformer_cpu_efficient_blank025.toml
├── data/                        로컬 평가 음원·정답
├── docs/
│   ├── guides/                  설치·청취·동기화
│   ├── reference/               구조·환경·측정 계약
│   ├── research/                평가 설계·최적화 과정
│   └── status.md                현재 판정·다음 작업
├── experiments/                 초기 실험, Zipformer Hailo 파티션 및 선택 실행
│   ├── hybrid_b9/              Hybrid ASR와 V1 직접 비교
│   ├── zipformer_b10a/         ONNX Encoder와 실시간 띄어쓰기 측정
│   ├── zipformer_b10b/         Encoder 상태 이동, 지속 띄어쓰기, ARM MatMul 진단
│   ├── zipformer_b5_1/          저음량·첫 토큰 대조 실행과 채점
│   ├── zipformer_b5_2/          탐색·선행 문맥·환경 잡음 대조
│   ├── zipformer_b6b/           CPU 런타임·스레드·Encoder 진단
│   ├── zipformer_b7/            저장 전사 표기 평가
│   └── zipformer_b8/            고정 CPU 설정의 독립·지속 검증
├── models/                      로컬 가중치
├── native/
│   └── gguf/                    C++ bridge·Hailo 연결
├── results/
│   ├── optimization/            로컬 원시 실행
│   └── summaries/optimization/  공유 실험 보고서
├── runtimes/                    장비별 외부 엔진·빌드
├── scripts/
│   └── edge_asr.py              공통 CLI
├── src/edge_asr/
│   ├── adapters/                모델별 추론 연결
│   ├── captions/                표시 정책·자막 후처리·안정성 집계
│   ├── qwen/realtime/           Qwen·오프라인 창 요청과 작업자
│   ├── tools/                   데이터 준비·실험 보고
│   │   ├── data/e0.py           E0 입력 구성과 해시 검증
│   │   ├── probes/zipformer_profile.py
│   │   └── reports/stream_parity.py
│   ├── viewer/                  Benchmark Studio 서버·브라우저 화면
│   └── replay.py                공통 PCM 입력과 자막 실행
└── tests/                       Host 회귀 검사
```

## 현재 상태와 다음 작업

V1을 유지합니다. ONNX 배치 축 후보 검증에 이어 Encoder 상태 이동과 ARM64 INT8 연산을 조사합니다. Studio에서 실시간 띄어쓰기의 연구 기록과 확정 전용 V1을 비교할 수 있습니다. CPU B0, Beam 8, Hailo와 Qwen의 원시 기록과 재현 설정은 비교에 사용합니다. [현재 상태](docs/status.md) · [로드맵](docs/research/zipformer-hailo.md) · [실측 색인](results/summaries/README.md) · [개발 절차](CONTRIBUTING.md)
