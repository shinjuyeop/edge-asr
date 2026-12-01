# B8 · 최종 RP5 CPU 배포 검증

CPU Efficient Greedy 0과 0.25의 공통 설정은 174M INT8, 320ms, PCM 공급 100ms, CPU 2스레드, ORT 스핀 대기 비활성화, 이득 없음이다. [B6-B 결과](../../results/summaries/zipformer-b6b-20261201.md) · [B7 표기 정책](../../results/summaries/zipformer-b7-20261201.md)

## 클럭 선별

같은 개발 PCM 92.943초, Greedy 0.25와 Kiwi, 기존 ondemand/냉각에서 1.5·1.8·2.1·2.4GHz 상한을 비교한다. 1.5GHz보다 decode p95를 10% 이상 줄이고, 공통 단어 표시 p95 악화가 0.10초 이내이며 가드 구간의 실측 온도가 75°C 이하이고 현재 제한이 0건인 가장 낮은 중간 상한을 선택한다. 충족하는 후보가 없으면 1.5GHz를 사용한다. 가드는 실제 CPU 주파수와 온도·제한을 기록한다. 추가 PMIC 표본은 VDD_CORE 레일 전압×전류다. 보드 전체 전력은 별도 전력계가 필요하다. 92.943초 검사는 온도 여유 선별이며 장시간 열 안전성은 L5로 확인한다.

## L4 설정 고정과 판정

`configs/zipformer/b8-validation.toml`을 커밋한 뒤 L4를 열어 서울 13개와 CV 36개로 분리한다. 같은 가중치·PCM·워밍업·채점 정책으로 각 집합에서 두 프로필을 1배속으로 한 번씩 측정한다. 서울은 원본 TextGrid 단어 끝을 사용한다. `ko_cer_v1` 전체 연결 CER를 우선 집계하고, 원음별로 단일 귀속이 가능한 결과의 문두와 빈 전사를 검수한다. 원음 귀속으로 검출하지 못한 문두 누락은 전체 연결 편집 경로에서도 확인한다.

0.25 채택은 합산 CER가 개선되고, 두 집합의 CER 증가가 각각 1.5%p 이내이며, 신규 빈 전사나 문두 연속 삭제 3자 이상 증가가 없을 때 가능하다. 서울 공통 단어 끝→표시와 주석 발화 중 갱신 공백 각각의 p95 증가가 0.10초 이하여야 한다. 두 실행의 드롭·실패·확정 유실이 없어야 한다. 이 기준은 독립 결과를 본 뒤 바꾸지 않는다. L4의 재생은 평가 완료 기록을 사용한다. [B4 기준](../../docs/guides/zipformer-b4.md#실험-전-판정-기준) · [E0 절차](../../docs/guides/zipformer-e0.md)

## 배포 경로 1배속과 길이 검증

`stress`의 첫 1,808.803초는 `long30`의 동일한 PCM·순서이고, 12초 무음과 재개가 뒤에 이어진다. 승인 후보에서 한 번의 지속 입력으로 두 조건을 확인한다. 같은 PCM의 raw 고속 실행을 따로 기록해 native 전사·토큰·구간 종료의 동등성을 검증한다. 후처리는 실제 1배속 실행에서 자체 발행 시각과 원문 보존을 검사한다.

RP5 저장소 루트에서 고정한 상한과 표시를 읽어 실행한다. 지속 시험의 `penalty`는 L4 판정에 따른 운영값 0.25다. 새 재현 실행은 기존 결과와 다른 `B8_OUT`에 저장한다.

```bash
plan=configs/zipformer/b8-validation.toml
cap=$(sed -n 's/^cpu_max_khz = //p' "$plan")
display=$(sed -n 's/^caption = "\(.*\)"/\1/p' "$plan")
export B8_OUT=results/optimization/zipformer-b8-reproduce-01

for suite in holdout-cv holdout-seoul; do
  for p in 0 0.25; do
    bash experiments/zipformer_b8/run.sh "$cap" "$p" "$display" paced "$suite" validation
  done
done

# B8에서 선정한 운영 프로필
penalty=0.25
bash experiments/zipformer_b8/run.sh "$cap" "$penalty" "$display" paced stress sustained
bash experiments/zipformer_b8/run.sh "$cap" "$penalty" raw fast stress parity
```

Host에서 밀봉을 푼 원시 기록을 분석한다. `runs`에 서울 0/0.25, CV 0/0.25를 순서대로 전달하면 L4 판정도 출력한다. 인자 한 개는 개별 실행 요약, 두 개는 같은 PCM의 대조다. 재생 시각 동등성은 `tools stream-parity`의 대상이 아니다.

```bash
PYTHONPATH=src .venv/bin/python -B -m experiments.zipformer_b8.analyze \
  --annotation data/evaluation/zipformer-e0-20261130-01/holdout-fixed.jsonl "${runs[@]}"
.venv/bin/python scripts/edge_asr.py tools stream-parity "$paced" "$fast"
```
