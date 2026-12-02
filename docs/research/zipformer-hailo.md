# Zipformer CPU·Hailo 개발 로드맵

기본 배포는 RP5의 CPU 단독 Zipformer로 한다. 한국어 실시간 자막의 정확도와 표시 품질을 유지하면서 전체 처리 비용을 줄이는 것이 목표다. 운영 기준은 V1 CPU Efficient Greedy 0.25다. CPU B0 Greedy는 기술 회귀 기준, CPU B1-C Beam 8은 정확도·장문 탐색 대조다. Hailo-8L 파티션은 선택형 연구 프로필로 보존하며 Qwen T·P8은 모델 간 비교에 사용한다. [기준 설정과 해시](../guides/zipformer.md) · [E0 평가 절차](../guides/zipformer-e0.md)

| 단계 | 결과물 |
| --- | --- |
| B2 필수 안정화 및 프로파일링 | 빈 가설 철회·종료 계약, 320ms CPU 병목과 장문 상태 비용, 첫 Hailo 경계 선정 |
| B3 Hailo 이식 가능성 검증 | 고정 파티션의 FP32 동등성, DFC 8L 파싱·양자화·HEF, 단독 수치와 왕복 시간 |
| B4 CPU + Hailo 기준선 확보 | Hailo 파티션과 CPU 나머지를 연결한 네이티브 320ms 실시간 기준선 |
| B6-A 더 큰 Encoder 파티션 이식 | Stack 3~5의 연속 Layer·Stack 경계, cache 양자화와 장치 왕복을 검증 |
| B5-1 저음량과 첫 토큰 | 인과적 입력 이득, warm-state 문두 누락, 독립 blank penalty 대조 |
| B5-2 탐색 개선 | 첫 토큰 정책의 일반화와 장문 Beam 비용 검증 |
| B6-B CPU 중심 추론 최적화 | ARM64 Encoder와 런타임 비용, 통제·배포 클럭의 실제 1배속 대조, 긴 세션 및 0.25 운영 검증 |
| B7 자막 품질 개선 | Kiwi 기반 확정 본문 띄어쓰기·문말 부호, 원문 보존·숫자 표기와 실제 추가 지연 검증 |
| B8 최종 통합 검증 | CPU Efficient Greedy 0·0.25의 E0 독립 49개, 30분 1배속·재개·동등성·청취 배포 |
| B9 V1 정리 | Hybrid 동일 입력 대조, Benchmark Studio, 공통 실행·자막·청취 모듈 |

## B3 실측과 B4 통합 후보

B3은 전체 CNN stem, 전체 subsampling과 대표 FFN을 FP32로 검증하고 6개 HEF를 실제 Hailo-8L에서 비교했다. B4의 주 후보는 A3n이며 CPU B0를 같은 날 대조한다. CNN stem A2는 정확도 대조, CPU BiasNorm을 쓰는 A3p는 정규화 오차 분리용이다. 상태와 규모를 고려해 단독 FFN과 중앙 stack 전체는 보류했다. [실측과 B4 검증 순서](../../results/summaries/zipformer-b3-20261130.md) · [재현 도구](../../experiments/zipformer_b3/README.md)

## B3에서 사용한 검증 절차

1. [B2 실측과 경계](../../results/summaries/zipformer-b2-20261130.md)의 A·B를 시작점으로 사용한다. CPU 런타임 대조는 같은 고정 PCM, 스레드, 1.5GHz 상한을 사용한다. 전체 모델의 Decoder, Joiner, Fbank, Endpoint, 스트림 소유권은 CPU에 둔다.
2. Host에 확보한 게시자 FP32 체크포인트 `models/zipformer-b2-20261130-01/epoch-99.pt`의 해시 `55aadb7d30adfd3e51bdca3ffbbaff9889be4acba45a2fc12455b492f25bb85a`를 검증한다. 게시자 INT8가 사용한 export 옵션과 체크포인트의 모델 키·shape를 대응시킨다. 전체 기준은 INT8 B0, 파티션의 수치 대조는 같은 원본 FP32 그래프다. 새 FP32 전체 ONNX가 필요하면 icefall streaming exporter·커밋·옵션을 고정한 뒤 첫 청크와 이미 채워진 상태에서 동일 차원·캐시 순서를 검증한다. [게시자 고정 리비전](https://huggingface.co/kangkyu/icefall-asr-ko-streaming-zipformer-174m/tree/f0e73b1653c3ea75898c6d949dd71c690c9121da)
3. B2에서 파싱한 `/conv/conv.0/Conv`의 FP32 `[1,1,45,80] → [1,8,43,80]` 경계로 DFC와 Host/RP5 레이아웃을 먼저 검증하고, 후보별 실제 FP32 텐서의 이름·shape·dtype·순서·클럭 경계를 고정한다. A 전체 또는 B의 한 FFN 연속 블록에서 CPU 분해와 왕복 비용을 대조한다. C는 depthwise·좌문맥·레이아웃이 따로 검증됐을 때, D는 작은 경계의 검증 이후 검토한다. ORT INT8의 동적 양자화 연산을 DFC 입력으로 옮기기보다 원본 float 분할을 사용한다. [Hailo DFC 문서](https://hailo.ai/developer-zone/documentation/dataflow-compiler-v3-34-0/)
4. L0, L1, 필요한 L2의 개발 PCM에서 초기 0 cache와 충분히 진행된 cache를 모두 골라 representative calibration을 만든다. 길이와 음량, 연속 발화·쉼, endpoint 전후 등 상태가 바뀌는 위치별로 분포와 sampling 규칙을 기록한다. 영점·랜덤 특징은 wiring 및 shape 시험에 둔다. L4와 평가에 남긴 독립 자료는 calibration에 사용하지 않는다.
5. Hailo-8L 대상으로 parse, optimize, compile과 calibration 자산 해시를 고정한다. standalone에서 CPU FP32→Hailo 출력 오차·포화와 per-tensor 변환 계수를 확인한다. RP5에서 변환·queue·enqueue/dequeue·DMA·wait을 포함한 호출 왕복 p50/p95와 CPU 시간, 상주 상태 크기, 실패율을 읽고, 치환한 CPU 벽시계의 절약이 전체 경계 비용보다 큰지 확인한다. 모델 상태·표시 경계가 보존된 조건에서 L0/L1을 통과한 후보를 B4에 넘긴다.

B4는 1.5GHz B0 대조로 통합 청크 p95, 첫 본문·단어 갱신·끝→확정, CER·실패, CPU 시간·RSS·발열·드롭을 기록한다. 해당 수치에 근거해 큰 파티션과 정확도 조정의 순서를 정한다.

## B6-A 시작 경계

1. B3의 Stack 4 첫 층 645노드 경계와 B2의 Stack 3~5 프로파일을 출발점으로 삼는다. 6개 cache 쌍과 마스크, 좌문맥을 포함한 배치 1의 FP32 경계를 재구성하고 진행된 스트리밍 상태의 입출력을 원본과 대조한다. B3에서 관측한 CPU p50은 3.466ms이며 FP32 논리 왕복은 243,904B였다. [B2 연산 분석](../../results/summaries/zipformer-b2-encoder-20261130.json) · [B3 연속 경계](../../results/summaries/zipformer-b3-20261130.md#중앙-encoder와-복수-hef)
2. 동적 Range·GatherElements와 Attention의 마스크·Softmax를 고정 shape에서 표현할 수 있는지 확인한다. 이어지는 FFN·Convolution까지 포함하는 연속 후보에서 상태 배치와 수명이 맞아야 한다. 활성값과 cache는 초기·진행·무음 후 상태에서 수치 오차와 포화를 따로 검증한다.
3. CPU 분할 대조에서 실제로 빠지는 연산과 별도 런타임 비용을 확인한다. RP5에서 전체 호출 왕복과 CPU 시간, A3n과 동시 상주 시 그룹 스케줄링 비용을 측정한다. B3의 추가 FFN은 L0 청크 p95를 63.42ms에서 79.58ms로 늘렸다. 다음 후보는 연속 경계 하나가 제거하는 연산량과 전체 스트리밍 비용을 함께 비교한다.

## B6-A 실측 결론과 B5·B6-B 이관

B6-A에서 원본 FP32 체크포인트 기반 연속 Encoder Layer(`s1_l0`·`s3_l0`·`s4_l0`), Single-Context 서브블록(`s3_l0_tail2`·`s4_l0_tail2`), Subsampling+Encoder 확장(`h4_a3n_ffn1`) 및 16-bit 혼합 정밀도(`a3n-a16body`)를 모두 RP5 1.5GHz에서 실측했다. 전체 Layer 1개는 Control Utilization 초과로 4 Context가 되어 PCIe Gen2 ×1 스트리밍에 의해 CPU 대비 3.2~10.0배 느렸고, 복수 HEF `ROUND_ROBIN` 교대 호출도 +11.6~+17.5ms가 추가되었다. 반면 단일 Single-Context 확장 `h4_a3n_ffn1`은 실제 1배속 L1 Pilot에서 B0 대비 CPU 시간 −5.5%, 청크 p95 −5.4%를 달성했다. 초저음량 warm-state 문두 누락이 CPU Subsampling 기반 `s4_l0_tail2`에서도 재현되어 추가 Encoder NPU 분할은 중단하고 B5(저음량·첫 토큰 개선)와 B6-B(CPU 런타임 및 Encoder 병목 검증)로 우선순위를 전환한다. [B6-A 전체 보고서](../../results/summaries/zipformer-b6a-20261130.md) · [B6-A 도구](../../experiments/zipformer_b6a/README.md)

B5-1의 제한 이득은 A3n 계열의 핵심 문두 누락을 복구했으나 다른 입력에서 회귀가 남았다. [B5-1 실측](../../results/summaries/zipformer-b5-1-20261201.md)

B5-2는 H0에서 선행 음성과 간격에 따라 문두 오류가 달라짐을 확인했다. 0.25가 일부 문맥에서 회복했지만 원래 2초 간격의 누락은 남았다. B6-B의 CPU 대조에서도 탐색 파라미터와 입력 PCM을 각각 고정한다. [B5-2 실측](../../results/summaries/zipformer-b5-2-20261201.md)

B6-B에서는 CPU 워커의 스핀 대기를 조정하고 Encoder 병목과 가중치 사전 패킹의 효과를 재확인했다. B7은 Kiwi를 확정 표시의 별도 계층에 검증했다. B8의 운영 기준은 CPU Efficient Greedy 0.25·1.5GHz 상한이다. Hailo H0·A16 Body·H4는 연구 기록으로 보존한다. [B6-B 실측](../../results/summaries/zipformer-b6b-20261201.md) · [B7 실측](../../results/summaries/zipformer-b7-20261201.md) · [B8 실측](../../results/summaries/zipformer-b8-20261201.md)

## B10·B11 검증 순서

B10-A의 배치 축 후보는 효과가 작고 RP5에서 토큰과 일부 최종 본문이 달라져 운영 적용을 보류했습니다. B10-B는 상태 복사·버퍼 수명과 S0·S1의 지속 비용을 분리했습니다. B10-C의 M=2 INT8 연구 커널은 실제 활성에서 수치가 같았으나, 여덟 가중치 교대와 전체 Encoder에서 단일 가중치 반복만큼의 이득이 나타나지 않았습니다. SwooshL 융합도 배포 연산보다 느렸습니다. [B10-A 실측](../../results/summaries/zipformer-b10a-20261202.md) · [B10-B 실측](../../results/summaries/zipformer-b10b-20261202.md) · [B10-C 실측](../../results/summaries/zipformer-b10c-20261202.md)

B6-B에서 native decode 중앙값 62.88ms 중 Encoder가 59.39ms였다. 연산자 추적에서는 Stack 3~5와 동적 INT8 MatMul이 큰 비중을 차지했다. 병렬 커널의 trace 시간은 실제 벽시계와 분리해 평가한다. [B6-B 계측](../../results/summaries/zipformer-b6b-20261201.md)

| 순서 | 출발점과 검증 |
| --- | --- |
| B10-A ONNX Fusion | Stack 3~5에서 변환과 메모리 경계를 포함한 반복 블록을 고른다. 같은 양자화·상태 입력의 중간 텐서 오차, native 토큰 및 확정 경계, 계측 없는 Decode p95로 판단한다. 그래프·런타임별 연산자 지원이 구현 난이도를 좌우한다. |
| B10-B cache와 버퍼 | B2에서 확인한 청크당 stack/unstack 복제 약 5.25MB부터 소유권과 수명을 추적한다. 복사량·할당 횟수와 cache 초기화/endpoint 동등성, 1배속 CPU·장문 RSS를 대조한다. 상태 ABI를 바꾸는 구현은 별도 경로에서 검증한다. |
| B10-C ARM64 INT8·ORT | 활성 경로의 MatMul 크기, 패킹, 변환과 현재 ORT 경로를 먼저 분리한다. 커널 벤치에 더해 actual ONNX 연산자와 전체 RP5 Decode·CPU 시간을 검증한다. 가중치 prepacking과 스핀 정책의 기존 절충을 대조한다. |
| B11 대체 추론 엔진 | 실제 연속 FFN과 상태 유지 Stack 4를 대조했다. 기존 ORT를 V1.1 운영에 유지한다. 다음은 더 작은 native 스트리밍 모델과 청크의 지연을 확인한다. [B11 실측](../../results/summaries/zipformer-b11-20261202.md) |

모든 단계에서 E0 개발 자료와 보존된 V1 원시를 사용한다. 정확도 개선을 주장할 후보는 설정을 고정한 뒤 새 독립 자료에서 확인한다.
