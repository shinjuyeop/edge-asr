# Zipformer CPU·Hailo 개발 로드맵

목표는 RP5 + Hailo-8L에서 한국어 실시간 자막의 정확도와 표시 품질을 유지하면서 전체 처리 비용을 줄이는 것이다. 운영 기준은 CPU B0 Greedy, 정확도·장문 탐색 대조는 CPU B1-C Beam 8이다. 기존 Qwen T·P8은 모델 간 비교에 사용한다. [기준 설정과 해시](../guides/zipformer.md) · [E0 평가 절차](../guides/zipformer-e0.md)

| 단계 | 결과물 |
| --- | --- |
| B2 필수 안정화 및 프로파일링 | 빈 가설 철회·종료 계약, 320ms CPU 병목과 장문 상태 비용, 첫 Hailo 경계 선정 |
| B3 Hailo 이식 가능성 검증 | 고정 파티션의 FP32 동등성, DFC 8L 파싱·양자화·HEF, 단독 수치와 왕복 시간 |
| B4 CPU + Hailo 기준선 확보 | Hailo 파티션과 CPU 나머지를 연결한 네이티브 320ms 실시간 기준선 |
| B5 인식 정확도 및 탐색 개선 | 저음량·첫 토큰·고유명사·숫자·정상 반복과 장문 Beam 비용 검증 |
| B6 CPU·NPU 통합 최적화 | 전송·레이아웃·동기화와 CPU 잔여 연산 최적화, 긴 세션 자원 검증 |
| B7 자막 품질 개선 | 확정 본문 기반 띄어쓰기·문장부호·숫자 표기·줄바꿈, 화면 안정성과 추가 지연 검증 |
| B8 최종 통합 검증 | E0 회귀와 새로운 독립 검증, 실제 1배속 장시간 가드·해시·배포 재현 |

## B3 실측과 B4 통합 후보

B3은 전체 CNN stem, 전체 subsampling과 대표 FFN을 FP32로 검증하고 6개 HEF를 실제 Hailo-8L에서 비교했다. B4의 주 후보는 A3n이며 CPU B0를 같은 날 대조한다. CNN stem A2는 정확도 대조, CPU BiasNorm을 쓰는 A3p는 정규화 오차 분리용이다. 상태와 규모를 고려해 단독 FFN과 중앙 stack 전체는 보류했다. [실측과 B4 검증 순서](../../results/summaries/zipformer-b3-20261130.md) · [재현 도구](../../experiments/zipformer_b3/README.md)

## B3에서 사용한 검증 절차

1. [B2 실측과 경계](../../results/summaries/zipformer-b2-20261130.md)의 A·B를 시작점으로 사용한다. CPU 런타임 대조는 같은 고정 PCM, 스레드, 1.5GHz 상한을 사용한다. 전체 모델의 Decoder, Joiner, Fbank, Endpoint, 스트림 소유권은 CPU에 둔다.
2. Host에 확보한 게시자 FP32 체크포인트 `models/zipformer-b2-20261130-01/epoch-99.pt`의 해시 `55aadb7d30adfd3e51bdca3ffbbaff9889be4acba45a2fc12455b492f25bb85a`를 검증한다. 게시자 INT8가 사용한 export 옵션과 체크포인트의 모델 키·shape를 대응시킨다. 전체 기준은 INT8 B0, 파티션의 수치 대조는 같은 원본 FP32 그래프다. 새 FP32 전체 ONNX가 필요하면 icefall streaming exporter·커밋·옵션을 고정한 뒤 첫 청크와 이미 채워진 상태에서 동일 차원·캐시 순서를 검증한다. [게시자 고정 리비전](https://huggingface.co/kangkyu/icefall-asr-ko-streaming-zipformer-174m/tree/f0e73b1653c3ea75898c6d949dd71c690c9121da)
3. B2에서 파싱한 `/conv/conv.0/Conv`의 FP32 `[1,1,45,80] → [1,8,43,80]` 경계로 DFC와 Host/RP5 레이아웃을 먼저 검증하고, 후보별 실제 FP32 텐서의 이름·shape·dtype·순서·클럭 경계를 고정한다. A 전체 또는 B의 한 FFN 연속 블록에서 CPU 분해와 왕복 비용을 대조한다. C는 depthwise·좌문맥·레이아웃이 따로 검증됐을 때, D는 작은 경계의 검증 이후 검토한다. ORT INT8의 동적 양자화 연산을 DFC 입력으로 옮기기보다 원본 float 분할을 사용한다. [Hailo DFC 문서](https://hailo.ai/developer-zone/documentation/dataflow-compiler-v3-34-0/)
4. L0, L1, 필요한 L2의 개발 PCM에서 초기 0 cache와 충분히 진행된 cache를 모두 골라 representative calibration을 만든다. 길이와 음량, 연속 발화·쉼, endpoint 전후 등 상태가 바뀌는 위치별로 분포와 sampling 규칙을 기록한다. 영점·랜덤 특징은 wiring 및 shape 시험에 둔다. L4와 평가에 남긴 독립 자료는 calibration에 사용하지 않는다.
5. Hailo-8L 대상으로 parse, optimize, compile과 calibration 자산 해시를 고정한다. standalone에서 CPU FP32→Hailo 출력 오차·포화와 per-tensor 변환 계수를 확인한다. RP5에서 변환·queue·enqueue/dequeue·DMA·wait을 포함한 호출 왕복 p50/p95와 CPU 시간, 상주 상태 크기, 실패율을 읽고, 치환한 CPU 벽시계의 절약이 전체 경계 비용보다 큰지 확인한다. 모델 상태·표시 경계가 보존된 조건에서 L0/L1을 통과한 후보를 B4에 넘긴다.

B4는 1.5GHz B0 대조로 통합 청크 p95, 첫 본문·단어 갱신·끝→확정, CER·실패, CPU 시간·RSS·발열·드롭을 기록한다. 해당 수치에 근거해 큰 파티션과 정확도 조정의 순서를 정한다.
