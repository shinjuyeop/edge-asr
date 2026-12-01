# Zipformer E0 평가 절차

B0 Greedy는 운영 기준이고, B1-C는 활성 경로 8개의 정확도·장문 탐색 비용 대조입니다. 두 프로필은 320ms 모델 청크, 100ms PCM 공급, 2스레드, 1.2초 trailing blank, encoder cache 유지, RP5 CPU 상한 1.5GHz를 공통 사용합니다. [모델 해시와 환경](zipformer.md) · [B1 실측](../../results/summaries/zipformer-b1-20261127.md)

## 필요한 입력만 고르기

`data/evaluation/zipformer-e0-20261130-01/catalog.json`은 manifest 해시, 갭을 포함한 전체 float32 PCM 해시, 원음 길이와 1배속 시간, 정규화 정답 문자 수, 확인 가능한 화자와 세트 간 WAV 공유를 기록합니다. `wav_s`는 파일 내부 침묵을 포함한 WAV 길이입니다. 2초 갭은 기존 B1과 같이 마지막 파일 뒤에도 붙고, EOF의 모델 padding은 입력 시간에서 제외합니다.

| 계층 | 선택값 | 용도 |
| --- | --- | --- |
| L0 | `smoke` | 모델 로딩, 일반·짧은 발화, 낮은 음량, 정상 반복, 무음, 빈 가설·endpoint·EOF 기본 동작 |
| L1 | `pilot` | 기존 17개 공통 선별. 작은 CER 차이는 확대 검증에서 확인 |
| L2 | `low-volume` | 8개 원음 × 0/−12/−24/−36dB. 첫 native 토큰, 첫 표시, 시작 구절 누락과 무음 대조 |
| L2 | `seoul8`, `natural-extra` | 단어 시간 주석을 따르는 자연발화. 간투사·말 바꾸기·정상 반복과 화면 갱신 |
| L2 | `endpoint` | 짧은 응답, 낭독 속 쉼, 12초 영점 뒤 재개, EOF와 확정 |
| L2 | `text` | 숫자·단위, 이름·전문용어, 영문 혼용, 정상 반복과 확정 표기 |
| L2 | `long1`, `long5`, `long10` | 기존 이어 붙인 KSS 입력 중 완전한 문장에서 끝나는 prefix. 상태·RSS·로그 증가와 청크 비용 |
| L2 | `silence` | 보존한 6개 영점과 6개 고정 seed Gaussian 잡음. 빈 가설·발행·오인식 |
| L3 | `fixed100`, `seoul8`, `reading4`, `cv24`, `cv36` | 고정 100개, 자연 8개, 연결 낭독 4개, 이미 사용한 CV 60개 |
| L4 | `holdout-fixed` | 고정 후보의 프로젝트 독립 검증. 새 서울 13개와 Common Voice 36개. 후보 설정을 잠근 뒤 실행 |
| L5 | `long30`, `stress` | 기존 30분 28초 반복 낭독. `stress`는 B1과 같이 12초 무음 뒤 재개 입력도 연속 공급 |

저음량은 signed PCM16 LE의 전체 입력에 (10^{dB/20})을 곱하고 float32로 보존한 뒤 최근접 정수로 재양자화합니다. 동률은 짝수로 반올림합니다. 원음 길이와 정답을 유지하고 원본 WAV·PCM 해시, 변환 후 RMS·peak dBFS, full-scale 표본과 변환 clipping을 기록합니다. 일치하는 기존 −24dB PCM은 그대로 참조합니다. 인공 감쇠와 Gaussian 잡음은 음원 자체가 작은 실제 입력과 평가 조건을 구분해 해석합니다.

서울 추가분과 홀드아웃은 로컬 ZIP의 원본 FLAC·TextGrid를 사용했습니다. 화자별 완전한 발화 경계에서 연속 구간을 택하고, 한 단어 계층의 정규화 문자열을 전체 정답과 대조했습니다. 라벨 불일치·배제 태그가 있는 구간은 원문을 수정하지 않고 제외했습니다. 공개 전사는 독립 청취 검수 전이므로 발화나 시간 주석이 불확실한 사례는 사람 검수로 넘깁니다. CV의 spoken TN 정답을 CER에 쓰며, ITN은 숫자 표기 진단용입니다. [서울말뭉치 원본](https://www.openslr.org/113/) · [Common Voice 처리·출처 기록](../../results/summaries/asr-rp5-model-comparison-20261127.md#확대-검증과-독립-자료)

## 실행 명령

Host에서 기존 입력이 있는 경우 목록만 조회하거나 검증할 수 있습니다. 최초 준비에는 보존한 Seoul ZIP, B1 입력 manifest, KSS 진단 원본과 Common Voice Parquet가 필요합니다. Parquet를 읽는 준비 실행에만 기존 `.venv-asr-comparison-inspect-20261127-01`의 PyArrow를 사용합니다. 준비는 기존 폴더를 덮어쓰지 않습니다.

```bash
# 아직 고정 폴더가 없는 경우 한 번 준비
.venv-asr-comparison-inspect-20261127-01/bin/python scripts/edge_asr.py tools prepare-e0
# 일상적으로 사용하는 목록·검산
.venv/bin/python scripts/edge_asr.py tools prepare-e0 --list
.venv/bin/python scripts/edge_asr.py tools prepare-e0 --suite pilot
.venv/bin/python scripts/edge_asr.py tools prepare-e0 --verify
```

### A. 저장 이벤트와 텍스트

```bash
history=results/optimization/zipformer-b1-20261127-01/rp5/seoul8-b1-c
.venv/bin/python scripts/edge_asr.py tools listen-qwen3 --port 8765 --run "$history"
.venv/bin/python scripts/edge_asr.py tools subtitle-metrics --run "$history" \
  --seoul-manifest data/evaluation/longform-20261117-01/natural.jsonl \
  --boundary-errors --output /tmp/e0-stored-seoul.json
```

RP5에서 같은 저장 실행은 경로의 `/rp5` 부분 없이 사용합니다. 기존 청취 세션이 끝난 뒤 목록을 바꿀 때도 포트 8765를 사용합니다. 저장된 `jobs.jsonl`은 부분·확정·빈 결과와 당시 발행 시계를 담습니다. `worker.json`의 확정 전사와 manifest 정답을 이용해 띄어쓰기·문장부호·숫자 표기를 평가합니다. 저장 기록 평가에서는 모델을 로드하지 않습니다. [청취 도구](listener.md)

### B. 고속 스트리밍과 C. 실제 1배속

RP5에서 실측할 때는 아래 명령을 기존 1.5GHz 상한과 열 가드 안에서 실행합니다. [장비와 가드 명령](zipformer.md#대표-실행)

```bash
e0=data/evaluation/zipformer-e0-20261130-01
config=configs/zipformer/b0.toml     # B1-C 또는 검토 중인 프로필로 바꿀 수 있음
out=results/optimization/zipformer-e0-example
.venv/bin/python scripts/edge_asr.py tools replay-asr --config "$config" \
  --manifest "$e0/pilot.jsonl" --gap-s 2 --output "$out-fast" --fast --trace-native
.venv/bin/python scripts/edge_asr.py tools replay-asr --config "$config" \
  --manifest "$e0/pilot.jsonl" --gap-s 2 --output "$out-paced" --trace-native
.venv/bin/python scripts/edge_asr.py tools stream-parity "$out-paced" "$out-fast"
```

고속 공급은 같은 PCM의 같은 100ms 범위를 한 번씩 같은 Transducer 세션에 넣습니다. 사라지는 요소는 실시간 시계 대기와 그 시계에 맞춰 공급하던 입력 큐입니다. Encoder·Predictor 상태, endpoint·reset, EOF·padding, 채점은 공통 구현을 사용합니다. 로그의 모드는 `unpaced`이고 타임스탬프는 실행 내부 관측입니다. 고속값은 CER·토큰·경계 선별과 연산 진단에 사용합니다. 첫 본문·첫 4글자·단어 지연·자막 갱신·큐·드롭·장시간 CPU와 온도는 실제 1배속에서 평가합니다. 운영 속도 비교는 토큰 추적의 추가 비용이 두 설정에 동일하도록 끄거나 양쪽에 같이 켭니다.

`--trace-native`는 빈 가설을 포함한 본문 변경과 endpoint·EOF에서 노출되는 native 토큰·음향 타임스탬프를 기록합니다. 첫 non-blank 진단은 본문이 빈 결과의 초기 공백 토큰을 제외하고, 첫 본문 토큰이 관측된 절대 PCM 끝 프레임과 토큰의 native 타임스탬프를 구분합니다. 로그는 이산 모델 청크에서 읽은 가설이며, 노출되지 않은 내부 경로는 측정하지 않습니다. 1배속의 단어 표시 보고서는 `subtitle-metrics --seoul-manifest … --word-baseline <같은 입력의 1배속 기준 실행>`으로 비교합니다. `word_display`는 일치 단어 수와 주석 대비 매칭률, `paired_word_display`는 두 실행이 공통으로 매칭한 단어의 지연과 분모를 제공합니다. `meaningful_fresh_gap_s`는 전 구간, `annotated_speech_fresh_gaps`는 주석 단어 사이 500ms 이하를 연결한 발화 구간에서만 계산합니다. 모델이 만든 확정 경계 기반 지표와도 구분합니다.

## 후보 선별과 판정

1. 새 작업의 위험과 통과 기준을 먼저 고정합니다. 저장 이벤트·텍스트 또는 단위 테스트에서 시작합니다. 모델 입력이나 이벤트 계약을 바꿨다면 L0에서 기본 동작을 검사합니다.
2. L1 또는 해당 L2로 후보를 줄입니다. CER의 치환·삽입·누락, 빈 전사, 철회·미종결, 처리 시간과 실패를 함께 확인합니다. 개선이 없거나, 드롭·실패·확정 유실이 있거나, 의미 있는 회귀가 생긴 후보는 조기 중단합니다.
3. 유망한 후보 1~2개만 설정·소스·가중치·채점 해시를 고정한 뒤 필요한 L3와 1배속 시험을 수행합니다. 모델 출력과 정확도를 바꾸는 후보는 L4를 한 번 평가합니다. 열·RSS·청크 비용의 지속성이 바뀌는 후보는 필요한 L5를 1배속으로 수행합니다.
4. 대상 문제의 개선과 다른 지표의 회귀를 종합해 채택·보류를 기록합니다. 동일 데이터 목표치를 맞출 때까지 설정을 바꾸면 그 세트는 개발 세트로 취급합니다. 홀드아웃 결과로 튜닝하게 되면 다음 최종 판정에는 새 독립 자료를 지정합니다.

| 작업 | 보통 필요한 범위 |
| --- | --- |
| B2 필수 안정화 및 프로파일링 | 서울 저장 이벤트와 UI 검사, L0·L2 endpoint 1배속, L2 long1/5/10과 CPU 프로파일 |
| B3 Hailo 이식 가능성 검증 | 고정 파티션 FP32 대조, 개별 파싱·양자화·왕복 시간, L0/L1 |
| B4 CPU + Hailo 기준선 확보 | L0 고속·1배속 동등성, L2 저음량·endpoint, L3 고속, 1배속 표시·L5 |
| B6-A Encoder 이식 확대 | 영역별 FP32·양자화 대조와 RP5 왕복, 통합 L0/L2·1배속 |
| B5-1 저음량·첫 토큰 | L0, L2 저음량·문두·무음, 선별 후 L1·자연발화·endpoint와 필요한 1배속 |
| B5-2 탐색 및 장문 비용 | L0·L1, 문두·저음량·무음 L2, 별도의 환경 잡음 개발군, 선별 후 L3·1배속·stream-parity. L4 보존 |
| B6-B CPU 중심 추론 최적화 | 동일 탐색 정책에서 L0/L1·long1 선별, L2/L3 동등성, 1.5·2.4GHz 1배속, 서울·연속 낭독 경계 검수. L4·30분 최종 검증은 B8 |
| B7 자막 품질 개선 | 저장 확정 전사·L2 text와 실제 1배속 대조. 원전사 CER, 표기 채점, 별도 후처리 발행 시각 |
| B8 최종 통합 검증 | 동일 PCM 클럭 대조, 동결한 두 프로필의 L4 서울 13개·CV 36개, L5 실제 1배속·무음 뒤 재개·고속 동등성 |

저장 기준선은 가중치, 실행 엔진과 모델 출력에 관련된 코드, 프로필, PCM·순서, 정답·정규화가 일치하는 정확도 비교에 사용합니다. 작은 지연 차이, CPU·RSS·발열, 런타임 변경은 같은 날 같은 RP5에서 필요한 범위만 다시 측정합니다. 결과에 각각 저장/당일 측정을 표시합니다. 새 자료의 기준선은 첫 사용 때 고정해서 보존합니다. L5의 반복 낭독 CER는 상태 검증에 사용합니다.

L4는 기존 파일·PCM·정답 중복 검사와 확인 가능한 화자 분리를 마친 뒤 고정합니다. 후보를 고정하기 전 L4 전사 공개·비교·튜닝을 하지 않습니다. 기존 CV 24+36개는 모두 L3입니다. 화자 메타데이터가 없는 CV와, Zipformer 게시자가 공개한 AIHub 혼합의 파일별 학습 목록은 중복을 완전히 확인할 수 없습니다. [E0 고정 자산과 RP5 검증 기록](../../results/summaries/zipformer-e0-20261130.md)

B8은 동결 커밋 `3c66a05`에서 처음 L4를 열어 두 집합을 각각 실제 1배속으로 비교했습니다. L5의 `stress`는 `long30`과 같은 첫 PCM을 보존하므로 한 번의 지속 실행에서 30분 상태와 무음 뒤 재개를 함께 확인했습니다. 고속 대조는 같은 입력의 native 동등성 확인에 사용합니다. [B8 동결과 실행](../../experiments/zipformer_b8/README.md) · [B8 검증 결과](../../results/summaries/zipformer-b8-20261201.md)
