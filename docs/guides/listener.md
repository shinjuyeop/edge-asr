# 음성·자막 청취 도구

`listen-qwen3`는 같은 연속 입력 이벤트 계약으로 **라이브 청취와 기록 재생**을 제공합니다. 원음·정답·실제 부분/확정 자막, 원음별 지연, 전체 연결 CER를 함께 확인합니다. 모델·스레드·캐시·갱신 간격은 실행 기록에서 읽으며 화면에 고정하지 않습니다.

청취 주소는 [http://127.0.0.1:8765](http://127.0.0.1:8765)로 통일합니다. 기록 목록을 바꿀 때는 실행 중인 평가가 끝난 뒤 기존 청취 서버를 종료하고, 원하는 `--run`을 넣어 같은 포트에서 시작합니다.

## Zipformer와 Qwen 파일 청취 비교

개발 PC 저장소 루트에서 다음 명령으로 RP5 청취 서버와 SSH 전달을 엽니다. 보드에 Hailo 장치를 여는 기존 세션이 필요한 경우 아래 분기가 보존한 드라이버 실행기를 사용합니다.

```bash
device=()
if ! ssh rp5 'test -c /dev/hailo0 && test -w /dev/hailo0'; then
  device=(--ssh-device-session results/maintenance/batch-litert-20261125-01/use-device.sh)
fi
.venv/bin/python scripts/edge_asr.py tools listen-qwen3 --ssh rp5 --port 8765 \
  --collection configs/zipformer/comparison_collection.toml "${device[@]}"
```

[청취 화면](http://127.0.0.1:8765)의 **기록 재생**에서 자료와 실행을 고르고 **기록 불러오기 → 재생**을 누릅니다. 원음별 표의 번호로 해당 파일을 다시 들을 수 있습니다. **라이브**에서는 CPU Efficient Greedy 0·0.25, B0 CPU Greedy, B1-C CPU Beam 8, B4-H0 A3n, Qwen T, Qwen P8을 선택할 수 있습니다. CPU Efficient는 표시한 CPU 상한을 추론 실행 동안 적용하며 Hailo 없이 작동합니다. 자료와 원음 범위를 선택한 뒤 **RP5 실행 준비 → 시작**으로 WAV를 1배속 공급합니다. 새 실행은 기록 재생 목록에 추가되며 서버 재시작 후에도 다시 열 수 있습니다.

파일럿 17개, 고정 100개, 서울 8개, 낭독 4개와 저음량·문두 대조는 라이브에서 같은 원음 목록·순서와 2초 파일 간격을 사용합니다. 고정한 파일럿 첫 음원은 워밍업에 사용합니다. 기존 Qwen T·P8의 고정·서울·낭독 기록은 당시에 사용한 0초 간격을 표시합니다. 동일 간격의 지연은 라이브에서 새로 비교할 수 있습니다. H4는 파일럿 실제 1배속 연구 기록으로 제공합니다. 독립 서울·Common Voice와 30분 지속·재개는 결과가 완료된 기록으로 제공합니다.

**B7 표기·저음량 대조 5개**의 B7 후처리 기록에서 **확정 자막** 메뉴를 **원본 전사**와 **후처리 표시** 사이에서 바꿀 수 있습니다. 처음엔 즉시 발행한 원본을 표시하고, 별도 발행 시각이 지나면 띄어쓰기와 일부 문말 부호를 적용한 확정 자막을 표시합니다. 512자를 넘는 확정 또는 후처리 이벤트가 없는 기존 기록은 원본이 표시됩니다. 표의 CER와 기본 지연은 원전사 기준이고, 실행 조건에서 후처리 지연을 따로 봅니다. [B7 표시 실측](../../results/summaries/zipformer-b7-20261201.md)

B4-H0는 기록으로 비교할 수 있는 연구 프로필입니다. 실행 준비에서 HailoRT·HEF·custom operator와 모델·런타임 SHA-256을 확인합니다. 실행 조건의 **오디오 가속**에는 장치 그룹 로딩 뒤 완료된 워밍업 A3n 호출 수가 나오며, 본 입력이 끝나면 성공한 native decode 호출 수도 표시됩니다. 고정 Encoder의 각 decode는 A3n을 동기 호출합니다. [프로필과 실패 복구](zipformer-b4.md) · [자료 및 기록 목록](../../configs/zipformer/comparison_collection.toml)

## 음성 경계 전후 비교

[청취 화면 열기](http://127.0.0.1:8765). **기록 재생**에서 `fixed-T`와 `fixed-P8`의 같은 `fleurs-1441445080190694850`를 재생합니다. **라이브**에서는 경계 프로필을 선택한 뒤 **준비 → 시작**으로 RP5의 Q8 + Hailo-8L 새 전사를 확인합니다.

서버를 다시 시작할 때 아래 명령을 저장소 루트에서 실행합니다. 이미 이 기록 목록을 제공 중이면 링크로 바로 접속합니다.

```bash
old=results/optimization/opt3/subtitle-continuity-20261123-01
run=results/optimization/opt3/boundary-20261124-01
device=()
if ! ssh rp5 'test -c /dev/hailo0'; then
  device=(--ssh-device-session results/maintenance/hailo8l-q8-20261120-01/with-device-02.sh)
fi
.venv/bin/python scripts/edge_asr.py tools listen-qwen3 \
  --ssh rp5 --port 8765 "${device[@]}" \
  --profile configs/listener_hailo_boundary.toml --profile configs/listener_hailo_continuity.toml --profile configs/listener_hailo_boundary_5s.toml \
  --profile configs/listener_hailo_cnn.toml \
  --manifest data/evaluation/longform-20261117-01/natural.jsonl \
  --manifest data/evaluation/longform-20261117-01/reading.jsonl \
  --manifest results/maintenance/boundary-20261124-01/reserved.jsonl \
  --run "$run/fixed-P8" --run "$old/fixed-T" --run "$run/fixed-P5G" \
  --run "$run/natural-P8" --run "$old/natural-T" \
  --run "$old/fixed-A" --run "$old/natural-A" \
  --run "$run/reading-P8" --run "$run/reading-T" \
  --run "$run/reserved-P8" --run "$run/reserved-T"
```

[같은 음향 시각의 원문·표시·열 조건 비교](../../results/summaries/optimization/boundary-20261124.md)

## Q8 + Hailo-8L 자막 비교와 실제 추론

위 명령으로 연 목록에도 `fixed-T`, `fixed-A`, `natural-T`, `natural-A`가 있습니다. 이 네 기록만 열려면 아래 명령으로 서버를 시작하고 [청취 화면](http://127.0.0.1:8765)을 엽니다.

```bash
run=results/optimization/opt3/subtitle-continuity-20261123-01
.venv/bin/python scripts/edge_asr.py tools listen-qwen3 \
  --ssh rp5 --port 8765 \
  --ssh-device-session results/maintenance/hailo8l-q8-20261120-01/with-device-02.sh \
  --profile configs/listener_hailo_continuity.toml --profile configs/listener_hailo_cnn.toml \
  --manifest data/evaluation/longform-20261117-01/natural.jsonl \
  --run "$run/fixed-T" --run "$run/fixed-A" --run "$run/natural-T" --run "$run/natural-A"
```

**기록 재생**은 저장한 자막을 표시합니다. **라이브**에서 추천 프로필·원음을 골라 준비하고 **시작**을 누르면 RP5가 현재 모델을 실행합니다. **마이크**는 RP5의 실제 입력 장치를 선택해야 합니다. 라이브와 마이크는 모델 로드·워밍업 뒤 장치 호출을 확인해 실행 조건에 표시합니다. Hailo 드라이버가 상시 설치된 보드에서는 임시 세션 옵션을 생략할 수 있습니다. 앞의 임시 세션은 실험 장비에 보존된 스크립트와 일치하는 커널·모듈·펌웨어를 사용합니다. 평가가 끝난 뒤 터미널에서 Ctrl+C로 닫습니다. [같은 원음 비교·장시간 결과](../../results/summaries/optimization/subtitle-continuity-20261123.md)

## 개발 PC·노트북에서 열기

현재 환경의 개발 PC 터미널에서 실행합니다. 먼저 Host 변경을 main에 push하고, RP5에 같은 소스를 동기화합니다. 다른 추론이 실행 중일 때는 새 평가를 시작하지 않습니다.

```bash
run=results/optimization/opt3/hailo-cnn-stack-20261123-01
.venv/bin/python scripts/edge_asr.py tools listen-qwen3 \
  --ssh rp5 --port 8765 \
  --profile configs/listener.toml \
  --run "$run/fixed-stack" --run "$run/fixed-conv" --run "$run/fixed-cpu" \
  --run results/optimization/opt3/realtime-prefix-cache-20261112-01/full100/on \
  --run results/optimization/opt3/realtime100-onnx-20261110-02/onnx-2t
```

이 명령은 RP5의 청취 서버를 SSH로 개발 PC에 연결합니다. 노트북에서는 개발 PC에 연결한 VS Code의 **Ports → Forward a Port → 8765**를 사용하고 안내된 로컬 주소를 엽니다. 개발 PC에서는 아래 링크를 클릭합니다.

[http://127.0.0.1:8765](http://127.0.0.1:8765)

Conv1·2·3 묶음은 **기록 재생**에서 `hailo-cnn-stack-20261123-01/fixed-stack`을 선택하고 **기록 불러오기 → 재생**을 누릅니다. 같은 원음의 Conv2 단독과 CPU 전용 결과는 각각 `fixed-conv`, `fixed-cpu`에서 들을 수 있습니다.

두 브라우저가 같은 실행을 볼 수 있고, 각 장비에서 음량을 조절합니다. 라이브 탭에서 준비한 실행은 다른 화면의 기록 목록에도 나타납니다. 준비·실행 중인 기록을 라이브로 보려면 라이브 모드에서 실행 ID를 선택하는 흐름을 사용합니다. 서버 종료나 브라우저 닫기로 이미 시작한 RP5 평가를 자동 중단하지 않습니다. **이 평가 중단** 버튼은 해당 서버가 실행한 평가만 중단하고 원시를 보존합니다. 종료 제한은 기존 thermal-run의 1800초·4GiB·운영 온도 기록을 사용합니다.

Host에 회수한 기록만 볼 때는 `--ssh`를 생략합니다. 이 경우 Host에서 실제 추론 준비 버튼을 누르지 않습니다.

```bash
.venv/bin/python scripts/edge_asr.py tools listen-qwen3 \
  --run results/optimization/opt3/realtime-prefix-cache-20261112-01/full100/on \
  --manifest data/evaluation/edge100-20261109-01/manifest.jsonl
```

원음 경로는 등록한 manifest에서 ID·SHA로 찾습니다. 다른 자료의 기록은 그 자료의 `--manifest`를 추가합니다. 당시 원음 순서·무음·프레임 좌표·전체 float PCM 해시가 맞아야 재생됩니다. 청취용 PCM16 WAV와 준비 manifest는 `results/listener/`에 별도 보존합니다.

## 화면 사용

화면은 실행 선택·재생 조작·정답/인식 자막·실행 전체 측정값·원음별 표 순으로 구성합니다. 긴 실행 이름은 선택 상자 아래에 전체 표시합니다. **실행 조건**은 설정 아래, **측정 기준과 미측정 범위**는 측정값 아래에서 펼쳐 확인합니다. 연결·관측 기록은 화면 아래에 있습니다.

좁은 화면에서는 설정과 자막을 세로로 배치하고, 긴 표는 가로로 스크롤합니다. 모드 탭은 방향키·Home/End로 이동한 뒤 Enter/Space로 선택합니다. 원음 번호 버튼은 키보드로도 재생할 수 있으며, 재정렬해도 현재 원음 표시를 유지합니다. 맨 앞의 **자막과 측정값으로 이동** 링크로 설정을 건너뛸 수 있습니다.

- **기록 재생:** 실행 선택 → 기록 불러오기 → 재생. 기본 **원음별 확인**은 한 음원만 들려주고, 그 원음에 해당하는 늦은 확정 결과까지 당시 발행 시각대로 표시한 뒤 멈춥니다. 정답과 누적 확정 전사를 읽고 **다음 음원**을 누릅니다. **이 음원 처음부터**와 표의 원음 번호로 다시 들을 수 있습니다. 원음 경계를 걸친 전사는 잘라 추정하지 않고 포함 사실을 표시합니다.
- **연속 재생:** 재생 방식을 **연속 재생 · 원래 시간축**으로 바꾸면 이전처럼 음성과 자막이 계속 진행됩니다. 원음별 멈춤은 기록 확인 기능이며 측정값·CER·원래 입력 순서/간격을 바꾸지 않습니다. 마이크 녹음 재생과 라이브 입력은 기존 동작을 유지합니다.
- **라이브:** 구성·전체/앞6개/개별 음원 선택 → RP5 실행 준비 → 워밍업·음원 로딩 완료 → 시작. 준비 후 180초 이내에 시작해야 합니다. 시작 예약은 3초 뒤이며 입력은 독립 프로세스에서 100ms·1배속으로 계속 진행합니다.
- **음원·구성 변경:** 보고 있는 준비/실행을 중단하고 종료를 확인한 뒤 음원·자막·시간축을 초기화합니다. 이후 **RP5 실행 준비**를 다시 누릅니다. 이전 결과는 별도 실행 ID로 보존하며, 같은 실행을 듣는 다른 화면에도 중단이 반영됩니다. 준비 요청·종료 처리 중에는 중복 조작을 막습니다. 새로고침 후 라이브 탭을 열면 이 서버의 진행 중인 평가를 다시 불러옵니다.
- **재생 종료:** 음원이 끝나도 남은 추론을 계속 받아 `음원 종료 · 추론 결과 대기`로 표시합니다. 마지막 정답을 유지하고 확정 전사를 펼쳐 보여줍니다. 추론이 끝나면 정답·전체 확정 전사·CER·지연을 화면에 유지합니다. 새 음원·구성·기록을 선택하거나 다시 준비할 때 초기화하며, 같은 모드 탭을 다시 눌러도 결과를 지우지 않습니다. 기록 재생도 늦은 최종 자막의 발행 시각까지 진행합니다.
- 정답 영역에는 **듣고 있는 원음**, 인식 영역에는 **자막이 처리한 원음 번호·구간·발행 시각**이 표시됩니다. 생성 중·부분 결과·확정·실패를 글자와 색으로 구분합니다. 늦은 결과는 해당 자막의 정답도 별도 표시합니다. 원문은 표시·채점에만 사용합니다.
- 라이브 입력은 오디오 일시정지에 따라 멈추지 않습니다. 소리만 끄려면 음량을 조절하고, 탐색은 종료 후 기록 모드에서 합니다.
- 원음별 표를 첫 표시/4자 지연 순으로 정렬해 늦은 사례를 듣습니다. **실행 전체 측정값**은 재생 위치의 순간값이 아닌 실행 통계입니다. WAV는 종료 통계, 마이크는 완료된 VAD/ASR 구간을 집계합니다. 아직 측정되지 않은 지연은 **—**, 채점할 수 없는 종료 실행의 CER는 **미측정**으로 표시합니다.
- 브라우저 관측 JSON은 접속한 장비에서 다운로드합니다. 시계 추정·수신 시각을 포함하며, 물리 화면·스피커 출력 실측은 아닙니다.

## RP5 USB 마이크

마이크는 **RP5에 직접 연결**합니다. 노트북/개발 PC의 브라우저는 RP5 결과를 봅니다. 브라우저 마이크 권한이나 음성 업로드를 사용하지 않습니다. RP5의 기존 `arecord`와 ALSA `plughw`로16kHz·모노·PCM16을 받으며 장치의 기본48kHz 등 변환은 ALSA가 처리합니다. Python 패키지·시스템 오디오 기본 설정은 바꾸지 않습니다.

2026-11-13 현재 연결된 `USB Audio Device`에서 수집→Qwen 추론→웹 자막→정상 종료→녹음 재생을 확인했습니다. [실제 검사 범위와 한계](../../results/summaries/optimization/microphone-web-20261113.md).

1. **마이크** 탭 → 입력 장치와 실행 구성을 선택합니다. 목록이 비면 **장치 새로 확인**을 누릅니다.
2. 최대 녹음 시간(기본120초·최대600초)을 선택합니다. CER를 확인하려면 읽을 정답을 미리 입력합니다. 비워두면 자유 발화이며 CER는 **미측정**입니다. WAV 목록은 모델 워밍업에만 사용합니다.
3. **RP5 실행 준비** → 워밍업 완료 → **마이크 시작**을 누릅니다.3초 예약 뒤 RP5 마이크에 말합니다. 원음 실시간 스피커 모니터링은 하지 않습니다.
4. 자막·확정 전사·입력 시간·레벨·클리핑·드롭·하드웨어 넘침·온도/제한을 확인합니다.
5. **마이크 입력 종료**를 누르거나 제한까지 기다립니다. 녹음을 끝내고 남은 추론을 배출하며 화면을 유지합니다. **이 평가 중단**은 강제 중단으로 미완료 기록을 남깁니다.
6. 종료 후 **녹음 재생**을 누르면 기록 재생으로 전환해 녹음과 자막을 다시 확인합니다. 재추론하지 않습니다. 새로고침 후 마이크 탭에서 이 서버의 진행 중인 입력에 다시 참여할 수 있습니다.

마이크의 첫/4자/최종 지연은 **완료된 VAD/ASR 구간**의 프레임 시작/끝 기준입니다. 녹음 시작부터 첫 말을 하기까지의 무음을 발화 지연으로 세지 않습니다. 아직 끝나지 않은 구간은 통계에 추가하지 않으며 자막은 생성 중에도 표시합니다. 하드웨어 ADC 시각·음향 단어 끝·물리 화면 지연은 미측정입니다. 전체 정답은 구간에 나누지 않고 정상 입력 종료 후 전체 확정 전사와 `ko_cer_v1`로 비교합니다. 의도한 문장 외 다른 말도 CER에 포함됩니다.

원음과 결과는 새 `results/optimization/opt3/microphone-날짜-시각-ID/`의 `recording.wav`, `worker.json`, `jobs.jsonl`, `capture.log`, `stream/`, 기존 열 계측에 저장합니다. 입력 큐10개(각100ms)가 넘치거나 장치가 끊기면 손실을 숨겨 이어 붙이지 않고 실패로 남깁니다. 하드웨어 넘침이 관측된 입력도 완료 평가로 처리하지 않습니다. WAV와 마이크는 장비 추론 잠금을 공유합니다.

## 지표·실패·동기화

첫 표시와 4자 표시는 **원음 파일 시작 → RP5 텍스트 이벤트 발행**입니다. 기존 보고서와 같이 성공 호출 중 한 원음에만 귀속된 이벤트를 집계합니다. 미출력은 0초로 채우지 않고 관측 수/전체 수로 표시합니다. 4자는 숫자·문자 기준이며 정답 정확도나 음향 단어 끝 지연을 뜻하지 않습니다. 실시간 카드의 첫 표시는 현재까지의 관측이므로 이후 호출 실패로 종료 통계에서 제외될 수 있습니다.

최종 반환은 **원음 파일 끝 → 마지막으로 겹치는 최종 결과**입니다. 파일 앞·뒤 무음이 포함될 수 있고 음향 발화 끝과 다릅니다. CER는 전체 입력 처리가 끝난 실행의 `final_transcript_score`를 사용합니다. 미완성 부분 자막을 전체 정답과 비교하지 않으며, 실패는 빈 최종 전사로 포함합니다. 미완료·중단 실행은 전체 CER를 표시하지 않습니다. 경계를 넘는 결과를 임의로 나눠 원음별 CER를 만들지 않습니다.

기록 재생은 브라우저에 음원을 미리 불러오고 Web Audio 출력 시간축에 원래 `published_s`를 배치합니다. 라이브는 준비 완료 후 서버 시계에 시작을 예약하고, 브라우저와 서버의 반복 왕복 요청으로 시계 차이를 추정합니다. 표시한 왕복/2는 편도 실측이 아니며 비대칭 경로·오디오 출력·브라우저 스케줄링 오차가 남습니다. RP5 실제 입력 시작은 `clock.json`으로 별도 기록합니다.

라이브 이벤트는 약300ms 간격의 증분 HTTP 관측으로 전달합니다. 화면에 표시한 발행→수신 추정에는 이 관측 대기와 SSH·브라우저 처리도 포함됩니다. 늦은 자막을 앞당겨 재생하지 않습니다. 네트워크 끊김은 표시하고 마지막 cursor부터 다시 받으며 RP5 입력을 역압으로 늦추지 않습니다. 청취 서버 동시 실행의 보드 부하는 기존 무관측 벤치마크와 다르므로 **라이브 청취 측정**으로 구분합니다.

### 저장된 경계 오류 검산

같은 원음의 확정 전사로 경계 양쪽에 같은 글자가 있는지, 그중 한쪽이 정답에 대한 문자 삽입인지 검산할 수 있습니다. 원본 단어 주석이 있는 서울말뭉치는 잘린 단어와 실제 단어 끝에서 본문이 처음 나타난 시점도 계산합니다. 저장소 루트의 Host에서 실행합니다.

```bash
run=results/optimization/opt3/subtitle-continuity-20261123-01/natural-T
.venv/bin/python scripts/edge_asr.py tools subtitle-metrics \
  --run "$run" --boundary-errors \
  --seoul-manifest data/evaluation/longform-20261117-01/natural.jsonl \
  --output /tmp/edge-asr-natural-boundaries.json
```

문장부호 원문이 있는 실행에는 `--punctuation-reference results/maintenance/boundary-20261124-01/punctuation.jsonl`을 추가합니다. 각 행의 `id`, `audio_sha256`, `reference`를 저장된 원음과 맞춘 뒤 종결·절 부호를 따로 집계합니다. 같은 순서와 PCM의 기준 실행 폴더를 `--boundary-baseline`으로 지정하면 양쪽 경계의 동일한 정답 위치에서 삽입·누락·치환을 비교합니다. 청취 화면의 미확정 끝 문장부호 보류 옵션은 확정 이력과 CER 원문을 보존합니다.

## 조건 변경·코드 위치

[청취 구성](../../configs/listener.toml)은 모델 TOML·입력 manifest·VAD 자산과 연속 옵션만 지정합니다. ONNX 구성은 `token_stream = false`로 지정합니다. 다른 조건은 이 파일을 별도 이름으로 만들고 `--profile`로 등록합니다. CLI는 기존 replay 인자 검증·실행기를 재사용합니다. 새 실행은 고유 `listen-날짜-시각-ID` 폴더에 기록하며 기존 설정·모델·결과를 덮어쓰지 않습니다.

- [viewer/](../../src/edge_asr/qwen/viewer/): `server.py` HTTP/SSH 진입점, `runs.py` 실행·음원 검증·증분 로그, `analysis.py` 기존 정의의 지연 집계, `web/` 공통 화면.
- [replay.py](../../src/edge_asr/qwen/realtime/replay.py): 선택 시작 예약과 실제 입력 시작 영수증. 옵션을 생략하면 기존 평가 경로입니다.
- [streaming.py](../../src/edge_asr/streaming.py): 입력 생산자 준비 후 선택 gate, 이후 기존 1배속·드롭 계약 유지.
- [테스트](../../tests/qwen/test_listener.py): 경계 귀속·실패·부분 행·음원 해시·HTTP·시작 gate 검사.

가변 요청 실행은 조건 표에 `가변 / 첫 … / 새 음성 … / 끝 여유 …`로 표시합니다. 원음별 **최대 갱신 공백**은 입력 중 같은 구간의 표시 문자·숫자 수가 이전 최대를 넘어선 시각 사이의 최대 간격입니다. 파일 시작·끝의 대기를 포함하고, 수정·접두부 재표시는 새 길이 증가로 세지 않습니다. 원음의 무음도 포함하며 의미 완성·부분 정답 정확도·물리 화면 지연을 뜻하지 않습니다. 입력 끝 뒤 대기는 최종 반환 지표로 확인합니다.

2026-11-13 비용 추정 대조는 **고정4초 · 비용 대조100개**와 **음성비용 가변 · 동일100개**를 선택합니다. 설정은 `results/optimization/opt3/realtime-cost-20261113-01/configs/listener-cost-{fixed,audio}.toml`, 기록은 같은 실행의 `full100/{fixed,audio}`입니다. 같은 해시 순서의100개를 사용하며 [공백 감소·철회/연산 증가](../../results/summaries/optimization/realtime-cost-20261113.md)를 함께 비교합니다. 기본은 고정을 유지합니다.

이전2026-11-12 total 가변 대조는 `고정 대조 · 동일 100개`와 `보완 가변 · 동일 100개`입니다. 기록 재생은 `realtime-adaptive100-20261112-01/fixed`와 `/adaptive`를 선택합니다. `현재 Qwen 개발 구성`은 같은100개 자산의 원본 목록 순서이므로 대조에는 각 실행의 짝 프로필을 사용합니다. 이전 기록·구성도 보존하며 다른 평가 묶음의 수치를 섞지 않습니다.

Q4 선별은 **Q8 가변 · Q4 대조6개**와 **Q4 가변 · 동일6개**입니다. 설정은 `results/optimization/opt3/realtime-q4-20261113-01/configs/listener-quant-{q8,q4}.toml`, 기록은 같은 실행의 `q8-before`/`q4`/`q8-after`입니다. [6개 실측](../../results/summaries/optimization/realtime-q4-20261113.md)은 메모리/최종 반환 이득과 최종 오류2개 증가를 함께 기록합니다.100개와 다른 음원 묶음입니다.

양쪽 Q4 비교는 **Q8/Q8 가변 · 양쪽 Q4 대조6개**와 **Q4/Q4 가변 · 동일6개**입니다. 프로필은 `results/optimization/opt3/realtime-both-q4-20261113-01/configs/listener-both-{q8,q4}.toml`, 저장 기록은 같은 실행의 `q8-before`/`both-q4`/`q8-after`입니다. 실행 조건에서 텍스트·오디오 양자화를 따로 확인합니다. [실측](../../results/summaries/optimization/realtime-both-q4-20261113.md)은 메모리 이득·첫 표시 개선 없음·최종 오류 증가를 함께 기록합니다.

Q4 스레드 대조의 새 프로필은 **Q4 prefill4T · 동일6개**이고, 저장 기록은 `prefill-q4-20261113-01/realtime2/{control-before,candidate,control-after}`입니다. 기존 Q4/Q4 가변 프로필은3T를 유지합니다. [4T 선별 결과](../../results/summaries/optimization/prefill-q4-20261113.md)는 첫 표시의 작은 개선·동일 CER·CPU 비용 증가를 함께 기록합니다.

## 연속 수정 자막 후보

청취 서버 실행 인자에 `--profile configs/listener_continuous.toml`을 추가하고 **빠른 Q4 · 연속 수정 자막**을 선택합니다. 파일 라이브와 RP5 마이크 모두 기존 실행 경로에 같은 정책을 적용합니다. 최신 활성 구간의 부분 자막을 교체하며 최근 확정 문맥은 남깁니다. 전체 확정 이력과 원음별 자동 정지·다음 음원·연속 기록 재생은 유지합니다.

최종 결과가 대기할 때 실행 중인 부분 생성을 다음 토큰에서 중단하려면 `--profile configs/listener_continuous_priority.toml`도 등록하고 **빠른 Q4 · 연속 수정 · 최종 우선**을 선택합니다. 단순히 새 음성이 들어왔다고 취소하지는 않습니다. 0.8초는 새 입력의 최소 증가량이며 실제 화면 갱신 주기를 보증하지 않습니다. 열 제한 또는 82°C 이상에서 신규 부분 요청을 쉬고, 현재 제한이 해제되고 78°C 이하로 내려오면 다시 갱신합니다.

냉각 조건을 유지하며 갱신 간격을 조절하는 새 후보는 `--profile configs/listener_continuous_paced.toml`의 **빠른 Q4 · 연속 수정 · 지속 부하 조절**입니다. 열 감속 중에도 최신 음성을 반영하되 후속 간격과 실제 계산량을 조절합니다. 확정 직전 요청은 최대0.8초 범위에서 합치고, 확정 대기 후0.35초 안에 끝나는 부분 결과는 완료시킵니다. 기존 프로필은 그대로 남으며 한 원음의 확정 자막을 확인한 뒤 ‘다음 음원’으로 진행하는 방식도 같습니다. [열·계산량 정책의 정확한 조건](qwen3_optimization.md#고정-냉각-조건의-지속-부하-조절).

이 프로필의 코드 연결, 모의 검사, RP5 파일 입력 실측, 실제 마이크·브라우저 확인은 서로 다른 검증 범위입니다. 실제 완료 범위는 현재 상태와 실험 요약을 확인합니다. 저장 기록을 재생하는 동안 모델을 다시 실행하지 않습니다.

부분 음성 창 실험은 **실험 Q4 · 1.99초 음성 창 캐시**(`configs/listener_partial_window.toml`)입니다. 기록은 `stream-cache-20261118-03/full100-window1990`과 `full100-baseline`이며 짧은 확인은 `pilot-window1990`을 사용합니다. 완료된 음성 창을 재사용하고 확정은 전체 구간을 계산합니다. 원음별 확정 확인·정지·다음 음원 흐름은 동일합니다. [갱신 공백 감소·확정 지연/자원 증가](../../results/summaries/optimization/audio-window-cache-20261118.md)를 함께 비교합니다.

긴 음원은 **긴 음원 · 자연발화8개 · 1.99초 창 캐시**, **긴 음원 · 낭독연결4개 · 1.99초 창 캐시** 프로필입니다. 기록 재생에서 `longform-stream-20261118-02/natural-window1990` 또는 `reading-window1990`을 선택하고, 같은 폴더의 `natural-baseline`/`reading-baseline`과 비교합니다. 각 파일은 약 1분이며 원음별 확정 확인·다음 음원 흐름을 유지합니다. [정확도·확정 지연·원음 경계 해석](../../results/summaries/optimization/longform-stream-20261118.md).

## 긴 음원 Q8 가변 갱신 듣기

개발 PC의 저장소에서 다음 명령으로 새 가변 프로필과 같은 빌드의 고정 대조 기록을 엽니다. [청취 화면](http://127.0.0.1:8765)의 **기록 재생**에서 `natural`(자연발화) 또는 `reading`(낭독)의 `fixed`와 `headroom`을 번갈아 선택합니다. **원음별 확인**은 각 파일 끝의 확정 자막을 읽은 뒤 다음 음원으로 넘길 수 있습니다.

```bash
run=results/optimization/opt3/q8-fresh-longform-20261118-01
.venv/bin/python scripts/edge_asr.py tools listen-qwen3 --ssh rp5 --port 8765 \
  --profile configs/listener_q8_headroom.toml \
  --manifest data/evaluation/longform-20261117-01/reading.jsonl \
  --run "$run/natural-headroom" --run "$run/natural-fixed" \
  --run "$run/reading-headroom" --run "$run/reading-fixed" \
  --run results/optimization/opt3/q8-fresh-reserve-20261118-02/natural-reserve
```

**라이브**에서 **Q8 · 최신 음성 가변 갱신**을 선택하면 RP5에서 새로 추론합니다. 첫 0.6초와 이후 1초는 요청할 수 있는 최소 음성 길이입니다. [실제 표시·확정 지연과 비교 결과](../../results/summaries/optimization/q8-fresh-longform-20261118.md)
