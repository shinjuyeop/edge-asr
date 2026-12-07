# Raspberry Pi 5 한국어 실시간 자막

Raspberry Pi 5(RP5)에서 한국어 음성을 받아 부분 자막을 갱신하고 발화가 끝나면 확정합니다. 주력 모델은 **한국어 Zipformer 174M INT8**입니다. 16kHz 모노 음성을 80ms씩 공급하고, CPU에서 320ms 증분 추론을 수행하며 encoder 상태를 이어 갑니다. WAV 1배속 입력으로 문자 오류와 자막 대기 시간을 함께 측정합니다.

## Edge ASR V1.3 운영과 평가

**Edge ASR V1.3은 CPU Efficient Greedy 0.25 · 2스레드 · ORT 스핀 대기 비활성화 · 1.5GHz 상한**입니다. 원전사는 즉시 발행하고 Kiwi가 말하는 동안 최근 자막의 띄어쓰기를 0.28초 정책으로 다듬습니다. RP5에서 V1.2와 같은 원음 5개의 CER는 4.15%였고 native 토큰·타임스탬프와 자막 확정이 일치했습니다. 30분 28초 WAV 준비의 최대 RSS는 354.9→185.3MiB였으며 3시간 52초 연속 입력을 완료했습니다. [설치](docs/guides/setup.md) · [배포 명령](docs/guides/zipformer.md#b8-운영-실행) · [B19 최종 실측](results/summaries/zipformer-b19-20261207.md)

**[Benchmark Studio](http://127.0.0.1:8765)**에서 대표 음성·자연발화·독립 평가·장시간 안정성 등 24개 데이터셋의 Edge ASR V1.3 실제 1배속 기록을 들을 수 있습니다. 같은 PCM이 확인된 기록에서는 이전 버전을 함께 재생하고, 원전사와 당시 발행한 Kiwi 자막을 전환할 수 있습니다. [Studio 시작과 청취](docs/guides/listener.md) · [B20 데이터셋 평가](results/summaries/zipformer-b20-20261207.md)

Studio의 **마이크** 탭에서 RP5 USB 마이크 또는 현재 브라우저의 마이크를 선택합니다. 집 PC의 마이크를 쓰려면 집 PC 브라우저에서 SSH로 전달한 localhost Studio를 엽니다. 말하는 동안 RP5의 Kiwi 자막을 보고, 후에 녹음과 자막을 열거나 WAV·TXT·VTT를 저장할 수 있습니다. [RP5 USB 마이크](docs/guides/listener.md#rp5-usb-마이크) · [집 PC 브라우저 마이크](docs/guides/listener.md#집-pc-브라우저-마이크)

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
│   ├── listener_zipformer_b12a_feed80.toml
│   ├── listener_zipformer_b12a_native160.toml
│   ├── listener_zipformer_b14.toml
│   ├── listener_zipformer_cpu_efficient.toml
│   ├── listener_zipformer_cpu_efficient_blank025.toml
│   └── listener_zipformer_final_spacing.toml
├── data/                        로컬 평가 음원·정답
├── docs/
│   ├── guides/                  설치·청취·동기화
│   ├── reference/               구조·환경·측정 계약
│   ├── research/                평가 설계·최적화 과정
│   └── status.md                현재 운영·검증 판정
├── experiments/                 초기 실험, Zipformer Hailo 파티션 및 선택 실행
│   ├── hybrid_b9/              Hybrid ASR와 V1 직접 비교
│   ├── zipformer_b10a/         ONNX Encoder와 실시간 띄어쓰기 측정
│   ├── zipformer_b10b/         Encoder 상태 이동, 지속 띄어쓰기, ARM MatMul 진단
│   ├── zipformer_b10c/         RP5 INT8 커널과 FFN 활성값 검증
│   ├── zipformer_b11/          연속 FFN·스트리밍 스택 엔진 비교
│   ├── zipformer_b12a/         PCM 공급과 native 청크 재수출 검증
│   ├── zipformer_b12b/         냉각·클럭 대조와 소형 스트리밍 모델 검증
│   ├── zipformer_b12c/         320ms INT4·Static INT8 변환과 실제 FFN 대조
│   ├── zipformer_b13/          한국어 화자 분리, GPU 학습과 RP5 스트리밍 검증
│   ├── zipformer_b14/          V1.1의 입력·확정·표시·조회와 지속 대조
│   ├── zipformer_b15/           한국어 문맥·저음량·표시 후보 선별
│   ├── zipformer_b16/           WAV 준비·장시간·자원 제한 실험과 검산
│   ├── zipformer_b20/           전체 데이터셋·마이크 검증과 집계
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

## 운영 검증과 복구

운영 복구 기준은 `edge-asr-v1.3`과 이전 `edge-asr-v1.2`입니다. 1시간·3시간 실제 1배속 시험과 CPU 자원 범위는 B19에, 모델·탐색·학습 후보의 판정은 B18에 있습니다. [B19 검증](results/summaries/zipformer-b19-20261207.md) · [B18 종합](results/summaries/zipformer-b18-20261204.md) · [복구 절차](docs/guides/deployment.md#설치-확인과-복구)

새 팬 케이스의 RP5는 CPU 단독으로 운영합니다. B12-B에서 V1.1의 클럭, 72M과 160ms 모델을 같은 원음으로 대조했습니다. Studio에서는 소형·160ms·INT4와 B0·Beam 8·Hailo·Qwen의 이전 1배속 기록도 확인할 수 있습니다. [B12-C 실측](results/summaries/zipformer-b12c-20261204.md) · [B12-B 실측](results/summaries/zipformer-b12b-20261204.md) · [현재 상태](docs/status.md) · [실측 색인](results/summaries/README.md) · [개발 절차](CONTRIBUTING.md)
