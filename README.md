# Edge ASR · Raspberry Pi 5 한국어 실시간 자막

Raspberry Pi 5(RP5) CPU에서 한국어 음성을 받아 말하는 동안 부분 자막을 표시하고, 발화가 끝나면 확정합니다. 공개 Zipformer 174M INT8을 기반으로 모델 선정, 보드 실행 최적화, 오디오·자막·청취 통합과 실측 검증을 수행한 프로젝트입니다. Zipformer의 기본 구조와 운영 가중치는 공개 모델에서 제공됩니다.

Edge ASR 자체 코드는 [MIT-0 라이선스](LICENSE)로 공개합니다. 누구나 출처 표기나 라이선스 사본 첨부 없이 수정, 재배포, 상업적 이용과 판매를 할 수 있습니다. [외부 코드·모델·음원](THIRD_PARTY.md)에는 각 배포처의 조건이 적용됩니다.

[설치](#새-raspberry-pi-5에서-시작하기) · [인수인계](docs/guides/deployment.md#인수인계-체크리스트) · [개발](CONTRIBUTING.md) · [실측과 한계](docs/status.md) · [패키지 변경 이력](CHANGELOG.md)

![공식 한국어 예제에서 원전사와 띄어쓰기 자막이 갱신되는 과정](docs/guides/media/official-captions.gif)

공식 예제를 개발 PC에서 1배속으로 처리한 발행 기록을 무음으로 재구성했습니다. RP5 실측은 아래 [운영 결과](#최종-운영-버전)를 참고하세요.

## 새 Raspberry Pi 5에서 시작하기

최신 `main`을 Git으로 받아 64비트 Raspberry Pi OS에서 일반 사용자로 실행합니다. ZIP 파일에는 실행 기록에 필요한 Git 정보가 없습니다. 인터넷 연결과 Python 3.11~3.13이 필요합니다. 기존 연구 환경은 Python 3.11이며 [RP5 새 설치](results/summaries/studio-1.3.1-rp5-20261216.md)는 Python 3.13.5에서 확인했습니다. Git, venv와 USB 마이크용 alsa-utils가 준비되어 있으면 첫 두 줄을 건너뛰세요.

```bash
sudo apt update
sudo apt install -y git python3-venv alsa-utils
git clone https://github.com/shinjuyeop/edge-asr.git
cd edge-asr
bash install.sh
bash start.sh
```

[Studio 열기](http://127.0.0.1:8765/#listener) → **라이브 → RP5 실행 준비 → 시작**을 누릅니다. 공식 한국어 예제의 정답은 “그는 괜찮은 척하려고 애쓰는 것 같았다.”입니다. **마이크** 탭에서 직접 말해 볼 수도 있습니다. 다음부터는 저장소에서 `bash start.sh`만 실행합니다.

- 서버를 열기 전에 `bash start.sh --check`로 설치를 진단할 수 있습니다. 실제 보드를 인수할 때는 `bash start.sh --check-rp5`로 장비 조건까지 확인하세요.
- [설치·다른 PC에서 접속·문제 해결](docs/guides/setup.md)에서 1.5GHz 상한을 위한 권한과 장비 조건을 확인하세요. 모델과 샘플은 설치할 때 내려받고 SHA-256을 검증합니다.
- [프로젝트 인수인계](docs/guides/deployment.md#인수인계-체크리스트)에서 새 장비와 기존 연구 환경의 차이, 원음·기록 위치와 복구 절차를 확인하세요. 기존 연구용 Studio에는 별도 자료가 필요합니다.
- [개발 및 테스트](CONTRIBUTING.md)와 [현재 상태](docs/status.md)에서 코드 변경 절차와 RP5 실측 범위를 확인하세요.

## 최종 운영 버전

**Edge ASR V1.3**은 320ms native Encoder의 상태를 유지하면서 16kHz 모노 PCM을 80ms씩 공급합니다. Greedy blank penalty 0.25, 추론 2스레드, ORT 스핀 대기 끔, RP5 CPU 상한 1.5GHz를 사용합니다. 원전사를 먼저 발행하고, Kiwi가 0.28초 정책으로 최근 부분 자막의 띄어쓰기를 갱신합니다. 1.2초 trailing blank와 EOF에서 확정합니다. [운영 설정과 복구](docs/status.md#edge-asr-v13-운영-구성) · [B19 최종 실측](results/summaries/zipformer-b19-20261207.md)

| RP5 검증 범위 | 결과 |
| --- | --- |
| B8 독립 L4 49개 | CER 7.74% |
| B14 독립 35개 | CER 8.36% |
| B19 대표 WAV 5개, 1배속 | CER 4.15%, 공통 단어 끝→표시 p95 0.789초, 단어 대응 103/146 |
| B19 3시간 52초 연속, 1배속 | Decode p95 66.89ms, 4코어 CPU 8.32%, 최고 54.55°C |
| 같은 장시간 실행의 건전성 | 입력 드롭·실패·확정 유실·열 제한 모두 0건 |
| B19 1.5GHz 고속 PCM 공급 | RTF 0.2124 |
| 전사를 보존한 최소 검증 CPU 조건 | 1.5GHz 상한 · 2코어 affinity · 추론 2스레드 |

B8과 B14는 각각 독립 표본의 검증 결과이며, B20에서 V1.3으로 해당 자료를 다시 평가하고 같은 CER를 확인했습니다. 고속 RTF는 대기 없는 공급에서 측정했습니다. [B8 독립 평가](results/summaries/zipformer-b8-20261201.md) · [B14 독립 평가](results/summaries/zipformer-b14-20261204.md) · [B19 연속·최소 CPU](results/summaries/zipformer-b19-20261207.md) · [B20 자료별 결과](results/summaries/zipformer-b20-20261207.md)

## 초기 기준 대비 개선

동일 파일럿 17개에서 Qwen P8과 공개 Zipformer 320ms가 공통으로 맞힌 111단어의 끝→표시 p95는 **8.09→0.90초**로 약 **88.9% 감소**했습니다. 파일럿 CER는 Qwen P8 **4.77%**, 초기 Zipformer **6.90%**, 최종 V1.3 **6.60%**입니다. Qwen의 파일럿 정확도와 비교해 Zipformer를 택한 이유는 발화 중 표시가 더 빠르고 상태를 이어 가며 RP5 CPU에서 운용할 수 있었기 때문입니다. [모델 선택 실측](results/summaries/asr-rp5-model-comparison-20261127.md) · [B20 파일럿](results/summaries/zipformer-b20-20261207.md)

| B0 → Greedy 0.25 인식 경로 | CER 또는 오류 수 |
| --- | ---: |
| 파일럿 17개 | 6.90% → 6.60% |
| Zeroth/FLEURS 고정 100개 | 9.80% → 8.99% |
| 서울 자연발화 8개 | 8.17% → 7.80% |
| L3 개발 자료 172개 | 9.20% → 8.68% |
| 저음량 대조 32개 | 18.42% → 16.79% |
| 문두 누락 회귀 12개 | 5.41% → 4.11% |
| L3 삭제 오류 | 302 → 251자 |

L3는 개발 자료의 합산이고 독립 평가와 표본이 다릅니다. [저음량·문두 대조](results/summaries/zipformer-b5-1-20261201.md) · [탐색 대조](results/summaries/zipformer-b5-2-20261201.md)

| 동일 조건에서 비교한 변경 | 관측값 |
| --- | --- |
| ORT 스핀 대기 끔, 1.5GHz의 동일 고속 PCM | 프로세스 CPU 시간 156.16→80.67초, 약 48.3% 감소. [B6-B](results/summaries/zipformer-b6b-20261201.md) |
| ORT 스핀 대기 끔, 동일 실제 1배속 | 4코어 CPU 점유율 17.97→8.43%, 약 53.1% 감소. [B6-B](results/summaries/zipformer-b6b-20261201.md) |
| V1.1→V1.2, PCM 공급 100→80ms와 Kiwi 0.5→0.28초 정책 통합 | 대표 5개 공통 단어 표시 p95 0.819→0.790초, 발화 중 갱신 공백 p95 0.700→0.640초. [B14](results/summaries/zipformer-b14-20261204.md) |
| V1.1→V1.2, 같은 30분 28초 입력 | 원전사→띄어쓰기 반영 p95 713→15.7ms, 약 97.8% 감소. 워커 최대 PSS 1,122.44→966.83MiB, 공급 진단 로그 204.77→52.28MiB, 약 74.5% 감소. [B14](results/summaries/zipformer-b14-20261204.md) |
| B14의 동일 브라우저 대조 | 원전사 발행→DOM 적용 p95 288→167ms. [B14](results/summaries/zipformer-b14-20261204.md) |
| V1.2→V1.3, RP5 같은 30분 28초 WAV | 입력 준비 프로세스 최대 RSS 354.9→185.3MiB, 약 47.8% 감소. 실제 1배속 추론 워커 최대 PSS 898.2→897.1MiB. [B19](results/summaries/zipformer-b19-20261207.md) |

WAV 준비 RSS는 RP5에서 별도로 잰 값입니다. B14와 B19는 native 기록 수준이 달라 각 실험의 내부 대조로 해석합니다. Host의 준비 단계 실측은 별도로 기록했습니다. [B16 준비 실측](results/summaries/zipformer-b16-20261204.md) · [B19 보드 대조](results/summaries/zipformer-b19-20261207.md)

## 시스템 구조

```mermaid
flowchart TD
  I["음성 입력<br/>WAV · USB · 브라우저"] --> P["RP5 ASR 스트림<br/>16kHz 모노 PCM · 80ms"]
  P --> Z["Zipformer 174M INT8<br/>320ms Encoder · cache<br/>Predictor · Joiner<br/>Greedy 0.25"]
  Z --> R["원전사 즉시 발행<br/>1.2초 endpoint · EOF 확정"]
  R --> S["Benchmark Studio · 8765"]
  R --> K["비동기 Kiwi"]
  K --> S
  S --> X["마이크 녹음 WAV<br/>원전사·Kiwi TXT / VTT"]
```

- **WAV**는 RP5에서 1배속으로 공급합니다.
- **USB 마이크**는 RP5의 ALSA에서 수집합니다.
- **브라우저 마이크**는 `getUserMedia`로 수집한 음성을 AudioWorklet에서 16kHz 모노 PCM16으로 변환합니다. 80ms HTTP 바이너리 블록을 SSH 터널로 RP5에 보냅니다.

RP5는 두 마이크의 PCM을 유한 캡처 큐를 거쳐 추론에 공급하고 녹음을 저장합니다.

[입력별 큐·세션·기록 구조](docs/reference/architecture.md) · [지표 정의](docs/reference/benchmark_design.md)

## 기존 연구 환경의 Benchmark Studio 실행

![Studio에서 같은 음원의 V1.3과 V1.2 자막을 나란히 재생하는 화면](docs/guides/media/studio-comparison.png)

기존 연구 장비에서 촬영한 비교 화면입니다. [FLEURS 한국어 전사와 이용 조건](THIRD_PARTY.md#저장소에-보존한-자료)을 확인하세요. 새 설치의 첫 화면에는 공식 예제 한 개가 표시됩니다.

[설치](docs/guides/setup.md)와 [RP5 동기화](docs/guides/deployment.md)를 마친 뒤 개발 PC의 저장소 루트에서 실행합니다.

```bash
.venv/bin/python scripts/edge_asr.py tools listen-asr --ssh rp5 --port 8765 \
  --collection configs/zipformer/comparison_collection.toml
```

브라우저에서 **http://127.0.0.1:8765**를 엽니다.

- **기록 재생**에서 동일 원음의 모델 자막을 비교하고 원전사와 실시간 띄어쓰기를 전환합니다. 원음별 CER·지연, 장시간 기록과 실제 자막 발행 시각을 확인할 수 있습니다. [청취 방법](docs/guides/listener.md)
- **라이브**에서 WAV와 원음 범위를 고른 뒤 **RP5 실행 준비 → 시작**으로 1배속 추론을 실행합니다. [운영 CLI와 프로필](docs/guides/zipformer.md#b8-운영-실행)
- **마이크**에서 RP5 USB 장치 또는 브라우저 장치를 선택해 녹음하고 자막을 확인합니다. **기록 재생 → 마이크 녹음**에서 이전 녹음과 자막을 다시 열고 WAV·TXT·VTT로 저장할 수 있습니다. 집 PC 물리 마이크 → 회사 개발 PC → RP5 경로에서 사용자가 실제 자막 동작을 확인했습니다. [USB 마이크](docs/guides/listener.md#rp5-usb-마이크) · [원격 브라우저 마이크](docs/guides/listener.md#집-pc-브라우저-마이크)

기존 연구 환경의 Studio는 **전체 188개 실험 기록**을 제공하며, V1.3 대표 24개에는 B19 기록 4개가 포함됩니다. B20 신규 평가 20개 자료에는 원음 항목 354개와 Kiwi 부분 자막 11,062건·확정 386건이 있습니다. 원음 항목에는 조건별 반복이 포함됩니다. [B20 평가 및 청취 검증](results/summaries/zipformer-b20-20261207.md)

최종 연구 발표의 1배속 시연 영상은 파일럿의 한국어 자연발화 발췌와 같은 구간을 재평가한 V1.3 실측 기록을 사용합니다. [음원 선정·지표·영상 재현](docs/guides/research_demo.md)

## 데이터셋별 정확도

| V1.3 1배속 평가 자료 | 원음 수 | CER |
| --- | ---: | ---: |
| 파일럿 | 17 | 6.60% |
| Zeroth/FLEURS 고정 100개 | 100 | 8.99% |
| 서울 자연발화 | 8 | 7.80% |
| 연속 낭독 | 4 | 7.15% |
| B8 독립 서울 자연발화 | 13 | 7.03% |
| B8 독립 Common Voice | 36 | 11.71% |
| B14 독립 평가 | 35 | 8.36% |
| 음량별 대조 | 32 | 16.79% |
| 문두 누락 회귀 | 12 | 4.11% |

CER는 `ko_cer_v1`로 집계합니다. B20 보고서에는 전체 자료별 오류 수, 지연, 자원, 무음 회귀와 미측정 항목이 있습니다. [B20 전체 표](results/summaries/zipformer-b20-20261207.md) · [CER·실패 집계 계약](docs/reference/benchmark_design.md)

## 장시간 안정성과 기술 선택

RP5 8GB에서 30분 28초, 1시간 6초와 3시간 52초의 연속 입력을 검증했습니다. 권장 운영 조건은 OS에서 4코어를 사용할 수 있게 두고 ASR 2스레드와 CPU 상한 1.5GHz를 적용하는 구성입니다. 2코어 제한에서도 대표 5개와 30분 입력의 전사를 보존했습니다. 1스레드로 줄이면 추론은 완료됐지만 native 토큰·타임스탬프·전사가 달라졌습니다. [장시간·자원 제한 실측](results/summaries/zipformer-b19-20261207.md)

Hailo, 더 짧은 native 청크, 소형 모델, INT4, 한국어 재학습과 문맥 후보는 원음별 정확도·표시 지연·지속 비용을 함께 비교했습니다. 최종 운영은 공개 320ms 모델의 CPU Greedy 0.25 구성을 채택했습니다. 기존 연구 설정과 기록은 비교와 재현에 사용합니다. [후보별 선택 근거](results/summaries/zipformer-b18-20261204.md) · [연구 색인](docs/research/README.md)

## 저장소 구조

자주 쓰는 경로를 표시했습니다. 숨김 설정, 대용량 모델·원음과 빌드·캐시, 보존 실험의 개별 파일은 생략했습니다.

```text
edge-asr/
├── benchmarks/                  평가 입력 명세
├── configs/
│   ├── legacy/                  이전 실행 설정
│   ├── model_comparison/        엔진 비교 설정
│   ├── quantization/            Qwen 양자화 비교
│   ├── zipformer/               운영·회귀 모델 설정과 Studio 목록
│   │   ├── b0.toml
│   │   ├── comparison_collection.toml
│   │   ├── cpu-efficient-blank025.toml
│   │   └── quickstart.toml
│   ├── gguf_realtime.toml
│   ├── listener_quickstart.toml
│   └── listener_zipformer_b14.toml
├── data/                        로컬 평가 원음·정답
├── docs/
│   ├── archive/                 보존 문서
│   ├── guides/                  설치·실행·청취·마이크·복구
│   │   ├── media/               Studio 화면과 공식 예제 자막 미리보기
│   │   ├── deployment.md
│   │   └── setup.md
│   ├── reference/               아키텍처·측정 계약·환경
│   ├── research/                연구 과정과 선택 근거
│   └── status.md
├── experiments/
│   ├── m1_zipformer/            초기 Zipformer 검증 원본
│   ├── zipformer_b16/           1배속 검증과 장시간·자원 집계
│   └── zipformer_b20/           V1.3 자료별 집계와 마이크 검증
├── models/                      로컬 모델 자산
├── native/
│   ├── gguf/                    C ABI와 Qwen 연구 연결
│   └── ort_trace/               ONNX Runtime 계측
├── results/
│   ├── optimization/            로컬 원시 실행
│   └── summaries/               공유 실측 보고서·JSON
├── runtimes/                    장비별 추론·Kiwi 런타임
├── scripts/
│   ├── edge_asr.py              공통 CLI
│   ├── render_research_demo.py   연구 발표 영상 생성
│   └── research_demo_timeline.mjs
├── src/
│   └── edge_asr/
│       ├── adapters/            모델별 런타임과 native 전사 세션
│       ├── captions/            자막 표시·기록·안정성
│       ├── legacy/              이전 실행 재현
│       ├── qwen/                Qwen 회귀·실시간 발화 세션
│       ├── tools/               데이터 준비·계측·보고
│       │   ├── data/
│       │   │   ├── download.py      모델·평가 자료 다운로드
│       │   │   └── studio_setup.py
│       │   └── probes/
│       │       └── studio.py
│       ├── viewer/
│       │   ├── web/             Studio 화면과 브라우저 마이크
│       │   ├── launch.py        추론 명령과 온도·클럭 조건
│       │   ├── runs.py          실행 상태·녹음·재생
│       │   └── server.py        HTTP 서버와 SSH 터널
│       ├── artifacts.py
│       ├── dataset.py
│       ├── microphone.py
│       ├── replay.py            추론 세션과 입력·종료 처리
│       ├── replay_options.py    CLI와 Studio의 공통 옵션
│       └── streaming.py
├── tests/
│   ├── common/
│   ├── legacy/
│   └── qwen/
├── AGENTS.md
├── CHANGELOG.md
├── CONTRIBUTING.md
├── install.sh                   새 장비 설치·무결성 검사
├── LICENSE                      자체 코드의 MIT-0 라이선스
├── pyproject.toml
├── README.md
├── start.sh                     새 장비 Studio 실행·진단
└── THIRD_PARTY.md
```

[문서 색인](docs/README.md) · [실측 보고서 색인](results/summaries/README.md) · [개발 절차](CONTRIBUTING.md)

## 검증 범위

RP5에 USB 마이크를 직접 연결해 V1.3에서 두 차례 녹음과 자막 확정을 확인했습니다. 총 68.24초 동안 입력 드롭과 추론 호출 실패는 없었습니다. [USB 마이크 실측](results/summaries/zipformer-usb-mic-20261210.md)

브라우저 마이크도 [개발 PC와 RP5 사이에서 검증](results/summaries/zipformer-b20-browser-mic-20261207.md)했습니다. 집–회사 구간과 물리 입력부터 화면 표시까지의 지연은 측정하지 않았습니다. [검증 범위와 남은 한계](docs/status.md#검증-범위와-남은-한계)
