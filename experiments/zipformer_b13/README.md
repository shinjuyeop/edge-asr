# B13 · 한국어 Zipformer 재학습

B13의 기준 소스는 `270ad50`, 운영 복구 태그는 `edge-asr-v1.1`이다.
원본 릴리스의 평균 가중치를 strict로 읽고 새 optimizer를 시작한다. 기존
320ms CPU Efficient Greedy 0.25와 B12의 160ms Greedy 및 Beam 4는 대조군이다.

## 평가와 선택 기준

- T0는 원본, T1은 16프레임, T2는 같은 배치와 초기 가중치에서 8·16프레임을
  절반씩 사용한다. Subsampling 이후 50Hz 기준이며 left context는 128프레임이다.
  8프레임은 최대 downsampling factor 8로 나누어진다. 학습 forward의 실제
  chunk mask와 stack별 크기를 함께 기록한다.
- 학습과 체크포인트 선택은 화자가 다른 training·validation만 쓴다. 기존 E0·B8
  L4·B12 회귀는 학습에서 제외한다. 새 독립 세트도 체크포인트 선택 전에 봉인한다.
- L0를 통과한 후보는 L1·L2를 평가한다. 확대 조건은 자체 V1.1 당일 대조 대비
  파일럿 CER +0.3%p 이내, 문두·저음량 각각 +0.5%p 이내다. 기존 정상 발화에서
  새로 연속 3자 이상 문두 누락, 빈 전사, 정상 무음의 허위 자막, 실패, 확정 유실이
  생기면 확대하지 않는다. 유일한 귀속이 어려운 발화는 자막 이벤트와 함께 판정한다.
- 320ms 운영 후보는 L3와 새 독립 자료에서 의미 있는 개선을 보여야 한다.
  새 독립 CER 개선 목표는 0.5%p 이상이다. 원음별 paired bootstrap의 95% 범위와
  양쪽 실측 오류를 함께 본다. 160ms 후보는 새 독립 CER 악화가 0.3%p 이내이며
  공통 단어 표시 p95가 50ms 이상 줄고 단어 coverage가 유지돼야 한다.
  같은 원음에서 실제 1배속을 실행한다. 신규 중대한 문두 회귀·빈 전사·허위 자막이나
  열 제한·드롭·실패·확정 유실이 있으면 채택하지 않는다. 30분 시험은 선별 후 수행한다.

## 재현 순서

`corpus.py`는 서울말뭉치의 발화와 자연 휴지에서 겹치지 않는 구간을 만든다.
기존 평가에 등장한 화자를 먼저 빼고 나머지 화자를 split별로 고정한다.
서울말뭉치의 CC BY-NC 2.0에 따라 이 자료로 얻은 체크포인트는 내부 비상업 연구용으로
관리한다. 모델과 음성 파일을 Git에 넣지 않는다.
[서울말뭉치 원본](https://www.openslr.org/113/) · [게시자 모델 카드](https://huggingface.co/kangkyu/icefall-asr-ko-streaming-zipformer-174m/tree/f0e73b1653c3ea75898c6d949dd71c690c9121da)

```bash
PYTHONPATH=src .venv/bin/python -B -m experiments.zipformer_b13.corpus "$corpus"
PYTHONPATH="src:$export_deps" "$train_python" -B -m experiments.zipformer_b13.train \
  "$icefall" "$checkpoint" "$tokens" "$corpus" "$run" --variant smoke \
  --steps 4 --save-every 4 --eval-files 8 --micro-batch 2 --accumulation 1
```

동일하게 T0·T1·T2를 새 결과 경로에서 실행한다. 중간 가중치, optimizer와 step은
원자적으로 기록한다. 동일 설정의 중간 체크포인트에서 이어갈 때 `--resume`을 사용한다.
Validation은 GPU에서 chunk mask를 적용한 전체 특징과 Greedy를 사용한다. 배포
ONNX의 streaming 상태·endpoint 및 실제 자막 지연은 B12 재수출과 RP5 평가에서 따로 확인한다.

두 학습군의 중간 체크포인트는 8·16프레임 validation CER 평균이 최소인 지점을
선택하고, 동률이면 앞선 step을 선택한다. 이후 실행은 해당 체크포인트를 고정한다.
재수출의 음향 좌표와 cache 검증은 B12-A와 같은 exporter를 사용한다. 새 체크포인트의
SHA-256을 기록한 아키텍처 JSON을 넘기고, 학습된 Predictor·Joiner도 함께 내보낸다.
[B12-A 재수출 절차](../zipformer_b12a/README.md#모델-규격과-재수출)

RP5의 `run.sh`는 `B12_OUT`에 명시한 새 실행 폴더를 사용한다. 학습된 구성은
`assets/<variant>/`의 `encoder.onnx`, `decoder.onnx`, `joiner.onnx`,
`tokens.txt`, `SHA256SUMS`에서 가져온다. FP32와 INT8은 별도 variant로
구성한다. `stock`, `native160`, `native160-beam4`는 보존한 대조 프로필이다.
회수한 실행과 Host 학습 변화는 `report.py`로 구조화한다.

T3는 T2에서 관측한 잡음 허위 자막에 대한 별도 대조다. T2와 같은 96스텝,
음성 배치와 청크를 유지하고 업데이트마다 정답이 빈 음성 없는 클립 한 개를 첫
micro-batch에 더한다. 클립은 1.5~2.5초의 디지털 무음과 −62~−31dBFS의
대역별 합성 잡음으로 구성한다. 새 seed를 사용하며 E0 무음·잡음 파형을 재사용하지
않는다. 후보 선택 기준과 RP5 확대 기준은 T1·T2와 동일하다.
