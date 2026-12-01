# 현재 상태와 다음 작업

2026-12-01 기준. 기본 배포는 RP5 CPU 단독 Zipformer 174M INT8 320ms다. B0 Greedy는 회귀 기준이다. Qwen T·P8과 Hailo 실측은 비교에 사용한다. [장비·런타임 기록](reference/environment.md)

## Zipformer B7·B8 최종 배포

운영 프로필은 **CPU Efficient Greedy 0.25, 1.5GHz 상한, CPU 2스레드, ORT 스핀 대기 비활성화**다. E0 독립 49개에서 같은 CPU 옵션의 Greedy 0 대비 CER가 8.08→7.74%, 서울 자연발화 13개에서 7.43→7.03%였다. 서울 공통 단어 표시 p95는 0.869초, 주석 발화 중 갱신 p95는 0.701초였다. 1.5GHz는 같은 개발 PCM의 클럭 대조에서 온도·전력과 지연을 함께 고려해 선택했다. [B8 실측](../results/summaries/zipformer-b8-20261201.md)

Kiwi 0.25.1은 즉시 발행한 원전사를 보존하면서 확정 자막의 띄어쓰기와 일부 문말 부호를 개선한다. B7 1배속 대조에서 추가 발행 p95는 39.8ms였고 최대 RSS가 448MiB 늘었다. 512자를 넘는 확정과 활성 부분은 원문을 표시한다. [B7 실측](../results/summaries/zipformer-b7-20261201.md) · [배포](guides/zipformer.md#b8-운영-실행) · [청취](guides/listener.md)

## Zipformer B6-B CPU 추론 최적화

2스레드 CPU Efficient는 ORT 워커의 스핀 대기를 끈다. 같은 Greedy 0.25의 1.5GHz 실제 1배속에서 4코어 점유율은 17.97→8.43%, 공통 단어 표시 p95는 0.819→0.820초였다. Greedy 0과 Greedy 0.25는 별도 설정으로 보존한다. 기존 Hailo 자산은 연구 대조용이다. [CPU 설정](guides/zipformer.md#b6-b-cpu-efficient) · [B6-B 실측](../results/summaries/zipformer-b6b-20261201.md)

## Zipformer B5-2 탐색 대조

CPU Greedy 0.25는 저음량 오류를 193→176자로 줄였고, 1배속 공통 단어 표시 p95는 0.818초로 같았다. L3 172개 CER도 9.20→8.68%로 낮췄다. 서울의 확정 경계가 달라진 사례가 있어 CPU 운영 검증 후보로 보존하고 기본은 B0를 유지한다. H0·a16body·H4의 원래 선행 문맥에서 문두 14자 누락은 남았다. [B5-2 실측과 운영 판단](../results/summaries/zipformer-b5-2-20261201.md)

## Zipformer B5-1 저음량·첫 토큰 검증

20ms 창의 제한 이득 `fixed12`는 L2 저음량 CPU B0의 CER를 18.42→13.26%, Hailo H0를 18.70→12.21%로 낮췄다. 기존 H0·a16body·H4에서 연결 음원의 문두 14자 누락을 제거했다. CPU에서는 다른 원음에 문두 8자 누락이 새로 생겼고 H0의 원래 음량 조건에서는 오류 1자가 늘었다. 운영 설정은 B0를 유지하고 이득과 blank penalty는 명시적 연구 대조로 보존한다. [B5-1 실측과 판정](../results/summaries/zipformer-b5-1-20261201.md)

## Zipformer B6-A 연속 Encoder 이식 및 A3n 진단

A3n 문두 누락(`fleurs-14278025439467391857`, −65.53dBFS)은 입력 클리핑이 아니라 연속 스트림(warm state)에서 CPU B0조차 `+0.57`에 불과한 첫 `'▁'` 토큰 마진이 8-bit 정적 양자화 섭동으로 반전되는 현상임을 확인했다. 혼합 정밀도 `a3n-a16body`는 98표본 MAE를 41% 줄이고 L2 `low-volume`을 H0 `196→194/1048`(B0 `193`)로 개선했으나, 초저음량 문두 누락은 CPU Subsampling 기반 `s4_l0_tail2`에서도 재현되었다.

원본 FP32 체크포인트로 연속 Encoder Layer(`s1_l0`·`s3_l0`·`s4_l0`)를 재구성·컴파일했으나 4-Context PCIe Gen2 ×1 가중치 스트리밍으로 CPU B0 대비 3.2~10.0배 느렸고, 복수 HEF `ROUND_ROBIN` 전환도 +11.6~+17.5ms가 추가되었다. 반면 단일 Single-Context 확장 `h4_a3n_ffn1`(Subsampling + Stack 1 L0 FFN1)은 당일 1.5GHz L1 Pilot 17개 실제 1배속에서 B0 대비 청크 p95 `65.76→62.19ms`(−5.4%), CPU 시간 `179.91→170.05초`(−5.5%), 최고 온도 `78.2→74.9°C`로 B4-H0를 상회했다. 초저음량 문두 누락이 남아 **운영 기본은 CPU B0를 유지**하고 `h4_a3n_ffn1`·`a3n-a16body`는 연구 프로필로 보존하며 다음 단계는 B5(저음량·첫 토큰 개선)와 B6-B(CPU 런타임과 Encoder 병목 검증)로 이어졌다. [B6-A 진단·실측 보고서](../results/summaries/zipformer-b6a-20261130.md) · [B6-A 도구](../experiments/zipformer_b6a/README.md)

## Zipformer B4 통합 검증

A3n의 L3 172개 합산 CER는 CPU B0 9.20%, B4-H0 9.32%였다. 저음량 L2에서 신규 빈 전사는 없었지만, 작은 음량의 원본에서 문장 앞 구절이 사라지는 오류를 당일 대조로 재현해 통합 기준선 채택을 보류했다. 운영은 CPU B0, B4-H0는 해시로 고정한 연구 대조에 사용한다. 다음 단계는 B6-A 연속 Encoder 파티션 검증이다. [B4 시험과 판단](../results/summaries/zipformer-b4-20261130.md) · [H0 재현 프로필](guides/zipformer-b4.md)

## Zipformer B3 Hailo-8L 실측

FP32 경계 6개를 실제 음성으로 양자화해 Hailo-8L에서 실행했다. 전체 subsampling A3n은 단독 CPU p50 6.63ms를 왕복 0.82ms로 줄였다. 파일럿 17개에서 B0는 68/985, A2는 64/985, A3n은 65/985였다. B0→A3n 1배속 청크 p95는 67.19→62.11ms, 4코어 CPU 점유율은 17.69→16.48%였다. [영역별 비교·1배속 예비 평가](../results/summaries/zipformer-b3-20261130.md) · [재현 명령](../experiments/zipformer_b3/README.md)

## Zipformer E0 평가

후속 작업의 입력을 L0~L5로 고정했습니다. 기존 1배속 기준 외에 저장 이벤트 재생과 동등성이 검증된 RP5 고속 스트리밍을 사용합니다. B2에서는 서울 B1-C의 저장 이벤트로 빈 가설 철회를 검증하고, 320ms CPU 프로파일과 Hailo 경계를 조사했습니다. [E0 평가 절차](guides/zipformer-e0.md) · [자산 및 실측](../results/summaries/zipformer-e0-20261130.md)

## Zipformer B1 탐색 검증

활성 경로 2·4·8 가운데 8을 확대했다. 고정 100개 CER는 9.80→8.76%, 새 독립 36개는 9.86→9.31%, 서울 8개는 8.17→8.08%였다. 서울에서 빈 가설로 돌아간 부분 표시가 한 건 남았고, 당일 30분 대조에서 청크 처리 p95는 66.72→163.35ms, CPU 점유는 18.50→30.44%였다. 두 장시간 실행에서 열 제한·드롭·실패는 0건이었다. **실시간 기본은 B0로 유지하고 B1-C는 정확도 대조로 보존한다.** [B1 단계별 실측과 다음 순서](../results/summaries/zipformer-b1-20261127.md)

## 한국어 실시간 ASR 모델 비교

**Zipformer 174M INT8 320 ms·2스레드**를 한국어 실시간 자막 주 후보로 선정했다. 17개 원음에서 새 본문 갱신 공백 p95는 1.30초, CER는 6.90%였다. Qwen T는 4.19초·6.09%, P8은 5.82초·4.77%였다. Zipformer의 서울 자연발화 CER는 8.17%, 독립 24개 CER는 12.58%로 독립 정확도 목표 12%를 넘었다. 30분 28초 시험에서는 CPU 18.6%, 최고 79.3°C, 열 제한·드롭·실패·확정 유실 0이었다. SenseVoice는 빠른 확정과 한국어 표기 품질의 대조로 사용한다. [B0 기준 설정](guides/zipformer.md) · [모델별 1배속·확대·지속 실측](../results/summaries/asr-rp5-model-comparison-20261127.md)

## 보존한 Qwen 비교 구성

| 용도 | 모델과 실행 정책 |
| --- | --- |
| 공유 회귀 기준 | Q8 CPU, 생성 2스레드·음성/Prefill 3스레드, 고정 텍스트 접두부 KV. 5초 구간, 첫 1초/이후 4초 갱신은 [대표 명령](guides/qwen3_optimization.md#현재-개발용-대표-명령)과 함께 적용한다. |
| 빠른 청취 T | Q8 + Hailo CNN, 생성 2·음성/Prefill 4스레드. 4초 구간과 짧은 쉼의 문맥을 사용한다. |
| 경계 정확도 P8 | T와 같은 모델·가속 경로. 3.4초부터 쉼의 중심을 찾고 최대 8초까지 문맥을 유지한다. |
| 비교 후보 | P8 부분 예산은 같은 확정 경계에서 새 음성과 계산 비용으로 후속 요청을 고르는 실험이다. P5G는 5초 경계와 뒤쪽 0.2초 여유의 절충안이다. 빠른 Q4는 디코더 속도 대조에 사용한다. [설정별 채택 상태](../configs/README.md) |

## Qwen 고정 100개 실측

고정 100개·891.145초·정답 3,848자, RP5 WAV 1배속 결과다. 확정 구간 수가 달라 지연은 공통 원음 끝을 기준으로 비교했다.

| 지표 | T | P8 |
| --- | ---: | ---: |
| 확정 문자 오류 (CER) | 460 (11.95%) | 374 (9.72%) |
| 첫 본문 / 최신 본문 갱신 공백 p95 | 4.13 / 4.00초 | 9.42 / 6.06초 |
| 공통 원음 끝 → 확정 p95 | 3.06초 | 5.42초 |
| 실패 / 입력 드롭 / 확정 유실 | 0 / 0 / 0 | 0 / 0 / 0 |
| 최고 CPU 온도 / 제한 경고 관측 시간 | 88.10°C / 835.48초 | 91.40°C / 890.13초 |

T는 이전 5초 CNN 구성에서 관측한 5초 초과 갱신 공백을 16회에서 0회로 줄였다. P8은 서울 자연발화의 주석 단어 881개 중 길이·쉼 경계가 단어 안을 가른 사례를 35개에서 7개로 줄였다. 낮은 음량에서의 VAD 누락, 열 보호 중 첫 요청 보류, 긴 부분 전사의 취소 비용은 남아 있다. 제한 경고 시간과 실제 클럭 하락 시간은 별도 지표다. [T 연속성](../results/summaries/optimization/subtitle-continuity-20261123.md) · [P8 경계·자원·장시간 검증](../results/summaries/optimization/boundary-20261124.md)

고정 텍스트 KV와 CNN 묶음은 채택했다. 음성 창 캐시와 확정 토큰 후보는 재현용 선택 구성으로 유지한다. 추가 NPU 이식, 이미 확정한 음성의 일괄 중첩, 인접 확정의 자동 재전사는 지연·오류·추가 호출 비용 때문에 보류했다. [의사결정 근거](research/optimization_history.md)

## CPU Prefill·Decode 실측

같은 Q8 가중치와 Hailo CNN을 사용해 RP5의 KleidiAI 실행 경로를 검증했다. 같은 5초에서 Audio Prefill은 0.602→0.387초, Decode는 75.0→73.1ms/토큰, 전체 호출은 2.602→2.353초였다. 고정 100개의 P8 확정 PCM 158개 중 47개에서 토큰열이 달라졌다. 첫 본문 p95는 저장 P8의 9.42초에서 8.92초로 줄었고, 총 추론은 두 실행 모두 약 775초였다. 30분 연속에서 입력 드롭·실패는 없었지만 전체 추론이 8.8% 늘고 서울 자연발화에서도 오류가 늘어 KleidiAI는 선택 대조용으로 둔다. [직접 대조·장문·독립 검증](../results/summaries/optimization/cpu-stages-20261126.md)

## Batch 기준과 LiteRT-LM 검증

고정 100개 중 사전에 고른 20개의 전체 WAV를 같은 Q8으로 전사했다. Hailo CNN을 사용하자 호출 합은 113.21→94.58초로 16.5% 줄고 CER는 8.01→9.26%로 높아졌다. 저장된 T/P8에서 파일별로 대응 가능한 18개는 Hailo Batch 74오류, T 89오류, P8 67오류였다. LiteRT-LM v0.20.0의 일반 ARM64 Python 경로는 공개 ASR 번들과 오디오 출력 규격이 달랐다. 공식 Omni 빌드가 시간 상한에서 끝나 한국어 전사와 C의 속도·정확도는 미측정이다. [동일 원음·PCM 비교와 공식 코드 조사](../results/summaries/optimization/batch-litert-20261125.md)

## P8 부분 전사 스케줄링

첫 PCM 상한과 새 음성·실측 비용 기반 후속 갱신을 적용한 후보는 고정 100개에서 P8 확정 158개의 PCM·토큰과 CER 9.72%를 유지했다. 당일 P8과 비교해 새 본문 없는 부분의 계산 합은 58.55→37.62초, 전체 추론은 743.16→735.67초였다. 첫 본문 p95 9.24초와 갱신 공백 p95 5.88초는 목표에 미달했고 서울 자연발화의 공통 주석 단어 표시 p95도 7.02→7.71초였다. 독립 자유대화 24개와 30분 부하에서도 확정 출력은 같았다. 장시간 전체 추론이 저장 P8 대비 10.7% 늘어 후보는 비교 프로필로 유지한다. [전체 RP5 대조](../results/summaries/optimization/partial-scheduling-20261125.md)

## 음향 분할과 강제 경계 복구

A는 음향으로 확인한 쉼에서 가변 분할했다. 고정 100개에서 T 대비 CER 11.95→11.15%, 강제 분할 107→62건이었으나 첫 본문 p95는 4.13→7.54초, 갱신 공백 p95는 4.00→5.47초였다. 서울의 단어 내부 절단은 35→23개로 줄고 낭독 오류는 118→125자로 늘었다. 독립 대화 6개에서도 CER는 12.76→11.93%, 첫 본문 p95는 6.70→8.28초였다. B의 선택적 중첩·지연 확정은 소규모 RP5 대조에서 복구한 경계가 없었다. A·B는 비교용이며 주 청취 구성은 T·P8을 유지한다. [실측 보고서](../results/summaries/optimization/adaptive-boundaries-20261126.md)

## 다음 작업

B8의 배포 구성을 기준으로 입력 드롭·확정 유실·발열을 회귀 검증한다. 정확도나 탐색 정책을 변경할 경우 B8 L4는 보존된 회귀 기록으로 사용하고 새 독립 자료를 확보한다. [단계별 로드맵](research/zipformer-hailo.md) · [E0 평가 절차](guides/zipformer-e0.md)

배치 수치는 모델 호출 비용 진단에 사용한다. 사용자 체감 개선 여부는 연속 입력 대조에서 판단한다. [배치 평가 기준](research/fixed100_baseline.md) · [연속 평가 조건](research/qwen_realtime.md)

실행별 조건·실패와 원시 경로는 [실험 색인](../results/summaries/optimization/README.md)에 있다. 이전 상태 문서에만 함께 적혀 있던 구조 이행 검증, 당시 검사 수와 중간 판정은 [정리 전 상태 기록](https://github.com/shinjuyeop/edge-asr/blob/619b0422c2f72c6fe4480b39f7ca32e2f848aba4/docs/status.md)에서 확인할 수 있다.
