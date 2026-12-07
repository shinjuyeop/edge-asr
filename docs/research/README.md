# 연구 색인

최종 운영 구성과 한계는 [현재 상태](../status.md)에서 확인합니다. 아래 자료는 모델 선정과 실험을 재현하는 데 사용합니다.

## Qwen과 초기 평가

[Qwen3-ASR 기반 ARM64 Edge 추론 최적화](qwen3_optimization.md)는 Qwen 연구의 단계별 계획과 판정 기준을 기록합니다.

실험에서 확인한 문제와 개발 방향의 변화는 [ASR 최적화 과정](optimization_history.md)에 정리합니다. 중요한 판단이 바뀔 때 갱신하며, 상세 조건·수치는 연결된 개별 보고서를 따릅니다.

양자화·부분 자막 대조에서 사용한 연속 입력 조건은 [Qwen 1배속 평가 설계](qwen_realtime.md)에 있습니다. 당시 비교 순서와 판정 기준은 [Qwen 연구 계획](qwen3_optimization.md)에 있습니다.

이전 모델 비교·VAD·Zip+Refine·병합 연구 문서는 [보관 색인](../archive/model-comparison/README.md), 실측 보고서는 [결과 색인](../../results/summaries/README.md)에 있습니다. 과거 계획의 다음 작업과 신규 OPT 단계를 섞지 않습니다.

첫 실행의 고정 조건과 코드 분석은 [OPT-0 소규모 프로토콜](opt0_pilot.md)에 있습니다.

OPT-1 계측 범위와 on/off 비교는 [호출 경계 계측 계획](opt1_profiling.md)을 따릅니다.

OPT-2 첫 엔진+자산 구성 비교는 [GGUF Q8_0 프로토콜](opt2_gguf.md)에 모델·빌드·입력·판정 기준을 고정합니다.

이후 기본 입력은 [고정100개](fixed100.md)입니다. Zeroth60·FLEURS40 원본 준비·선정·Host/RP5 검증을 ASR 실측과 구분합니다.

보완 입력인 [약1분 긴 발화 세트](longform.md)는 자연발화8개·낭독 연결4개입니다. 배포 전사 기반 개발 세트이며 기존100개와 별도 집계하고 독립 청취 검수·RP5 성능 측정과 구분합니다.

새100개의 실제 초기값은 [ONNX 출발 기준선·GGUF 비교 프로토콜](fixed100_baseline.md)을 따릅니다. 양자화된 기존 ONNX 구성을 출발 참조로 유지하고 이후 GGUF 최적화는 같은 입력의 GGUF2T와 비교합니다.

고정 100개 최초 실측값과 재부팅 중단·재시도 결과는 [고정100개 기준선 보고서](../../results/summaries/optimization/fixed100-baseline-20261109.md)에 분리해 기록했습니다.

## Zipformer RP5 채택 근거

| 연구 | 검증 자료 |
| --- | --- |
| 공개 320ms 모델과 Qwen 선택 | [같은 파일럿 모델 비교](../../results/summaries/asr-rp5-model-comparison-20261127.md) |
| Greedy 0.25와 CPU Efficient | [B5-2 탐색·저음량](../../results/summaries/zipformer-b5-2-20261201.md) · [B6-B 스레드·ORT](../../results/summaries/zipformer-b6b-20261201.md) · [B8 독립·지속 검증](../../results/summaries/zipformer-b8-20261201.md) |
| 증분 Encoder·캐시·INT8 커널 | [B10-A](../../results/summaries/zipformer-b10a-20261202.md) · [B10-B](../../results/summaries/zipformer-b10b-20261202.md) · [B10-C](../../results/summaries/zipformer-b10c-20261202.md) · [B11](../../results/summaries/zipformer-b11-20261202.md) |
| PCM 주기·native 청크·소형 모델·양자화 | [B12-A](../../results/summaries/zipformer-b12a-20261202.md) · [B12-B](../../results/summaries/zipformer-b12b-20261204.md) · [B12-C](../../results/summaries/zipformer-b12c-20261204.md) |
| 한국어 재학습·표시·문맥 | [B13](../../results/summaries/zipformer-b13-20261204.md) · [B14](../../results/summaries/zipformer-b14-20261204.md) · [B15](../../results/summaries/zipformer-b15-20261204.md) |
| 최종 선택·장시간·전체 평가 | [B18 후보 판정](../../results/summaries/zipformer-b18-20261204.md) · [B19 운영](../../results/summaries/zipformer-b19-20261207.md) · [B20 데이터셋](../../results/summaries/zipformer-b20-20261207.md) |
