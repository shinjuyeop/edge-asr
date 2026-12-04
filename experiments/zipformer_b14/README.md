# B14 · V1.1 실시간 경로와 정확도

V1.1 `b7156e4`의 320ms INT8 모델, blank penalty 0.25, 스레드 2,
1.5GHz 상한, ORT 스핀 대기 비활성화와 EOF 0.64초를 기준으로 사용한다.
누적 출력의 조회·표시 정책은 선택형으로 비교한다. 대조의 음원·순서·
워밍업·채점·clock을 유지한다.

## 사전 기준

- 품질 후보는 파일럿 CER +0.3%p, 문두·저음량 CER 각각 +0.5%p 이내다.
  신규 연속 3자 이상 문두 누락, 빈 전사, 잡음 허위 표시·확정, 확정
  유실, 입력 드롭·실패가 없어야 한다. 귀속이 모호해진 경우 양쪽의
  전체 연결 오류와 경계 이벤트를 본다.
- 저음량 개선은 오류가 1%p 이상 줄고 일반 음량과 새 배경 잡음 검사에
  회귀가 없을 때 확대한다. 독립 CER 개선 도전 목표는 0.5%p다.
- 80ms 공급은 토큰·음향 좌표·최종 전사가 같으면서 공통 단어 표시
  p95 ≥20ms 또는 발화 중 갱신 공백 p95 ≥40ms 개선일 때 후보로 남긴다.
- Endpoint는 원음 끝→확정 p95 ≥120ms 개선과 품질 게이트를 함께
  통과해야 한다. 중간 휴지에서 새 조기 고아 단편이 생기면 제외한다.
- 0.28초 표기 정책은 원문과 확정 표기를 지키며 정책 포함 표시 지연
  p95를 ≥80ms 줄이고 실제 4코어 CPU 증가가 1%p 미만일 때 후보로
  남긴다. 대체 표시·수정이 크게 늘면 분리해 검토한다.
- 메모리 후보는 원시 기록과 토큰·경계를 보존한다. 30분 최대 PSS를
  ≥50MiB 줄이거나 입력·조회 단계의 유의미한 중복 작업을 없애면서
  속도·메모리의 운영 회귀가 없으면 해당 효과를 분리해 판단한다.
  실제 1배속에 열 제한과 기능 실패가 없어야 한다.
- 확대할 경우 기존 L4와 분리한 새 독립 자료에서 당일 V1.1과 비교한다.
  공급·띄어쓰기·조회 후보의 native 동등성은 CER와 별도로 검증한다.

## 비교

`B14_OUT`은 새 결과 디렉터리다. Native 320ms 가중치는 공통이며 각
구성은 기준으로부터 한 개의 정책을 바꾼다. `integrated`는 공급 80ms,
Kiwi 0.28초, Decode 후 가설 조회, 반복 공급 로그 압축을 함께 측정한다.
채택된 조건을 재현할 때는 `B14_INTEGRATED_INPUT`,
`B14_INTEGRATED_CAPTION`, `B14_INTEGRATED_ENDPOINT`를 지정한다.
이 구성의 선택은 개별 효과와 품질 게이트를 확인한 후 한다.

```bash
B14_OUT="$new_run" bash experiments/zipformer_b14/run.sh fast endpoint stock endpoint10 endpoint08
B14_OUT="$new_run" bash experiments/zipformer_b14/run.sh paced paired stock feed80 space028 results
```

`gain`은 20ms 창의 음량과 lag-1 상관을 보고 최대 9dB까지 단계적으로
증폭한다. 상관은 값싼 의사 결정 입력이며 VAD나 정답 확률이 아니다.
PCM을 버리거나 별도 입력 지연을 추가하지 않는다. `arena`의 glibc
설정은 자식 평가 프로세스에만 전달한다. `results`는 새 Decode가 없는
공급 요청에서 반복적인 native 전체 가설 조회를 생략한다.

`logs`는 동일한 긴 전사가 계속 반환되는 경우 직전 청크 번호를
`stream/decoder.jsonl`에 기록한다. 일자와 원래 타이밍은 그대로 남는다.
`edge_asr.streaming.iter_decoder_events`가 기존·새 로그의 각 행을 읽고
원래 `text`를 복원한다. Studio의 `jobs.jsonl`, Kiwi 표시, native
추적은 같은 계약을 유지한다. 이 실험은 `paced`에서 실행한다.

`B14_OUT="$new_run" bash experiments/zipformer_b14/heap.sh`는 RP5의
`long5` 고속 입력에서 glibc와 Python 할당을 표본화한다. 재생이 끝난
후 GC와 `malloc_trim` 전후 값을 남긴다. 진단 오버헤드를 포함하므로
고속 RTF 및 운영 메모리 대조의 측정값으로 사용하지 않는다.

근거 JSON은 RP5 사본을 SHA-256으로 검증한 뒤 생성한다.

```bash
PYTHONPATH=src:. .venv/bin/python -m experiments.zipformer_b14.report \
  results/optimization/zipformer-b14-20261204-01 \
  results/summaries/zipformer-b14-20261204.json \
  --freeze data/evaluation/zipformer-b14-20261204-01/freeze.json
```
