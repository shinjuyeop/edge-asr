# Zipformer B10-C ARM64 INT8 커널

## 비교 조건

기준 커밋은 `6934509`다. RP5 8GB Cortex-A76에서 Zipformer V1 INT8 320ms, 100ms PCM 공급, sherpa-onnx 2.0.1, 내장 ORT 1.28.2, 2스레드·스핀 대기 끔·1.5GHz 상한·Greedy 0.25를 사용했다. B10-A의 배치 고정과 B10-B의 cache 이동은 운영 기준과 실험 모두에서 제외했다. 장시간 PSS 기준과 현재 S1·접두부 기록은 B10-B에서 이어 받는다. [B10-A](zipformer-b10a-20261202.md) · [B10-B](zipformer-b10b-20261202.md)

## 배포 ORT의 실제 연산

보드의 `asimddp`와 배포 ORT에서 기록한 `MlasGemmU8X8KernelUdot`를 확인했다. 배포 바이너리의 Dot Product 루프는 이미 두 행을 처리하고 출력 채널 32개를 블로킹한다. 기존 `DynamicQuantizeMatMul::Compute`에서는 양자화 범위 산출, activation 변환, MatMul 형상 준비 및 `MatMulIntegerToFloatBase::ComputeCommon`으로 이어지는 경로를 확인했다. UDOT의 packed 경로와 A/B packing도 별도 심볼로 관측됐다. [B6-B의 선행 계측](zipformer-b6b-20261201.md)

24초 V1의 별도 프로세스 PMU는 로딩, 워밍업, 공급과 배출까지 포함한다. 사용자 영역 cycles 256.25억, instructions 370.51억, L1D refill 4.17억, L2D refill 2.86억, memory-access event 113.72억, backend-stall event 115.11억이었다. memory-access event는 전송 바이트를 제공하지 않는다. 다른 실행의 cycles 표본에서 UDOT 14.24%, A packing 0.41%, B packing 0.96%가 관측됐다. B packing에는 로딩 구간이 포함된다. 개별 표본 비율을 Encoder 벽시계로 환산하지 않았다.

배포 ORT와 재현한 실험은 같은 라이브러리를 사용했다. 독립 벤치마크에서 두 연산 모두 동일한 ORT 호출·출력 할당 경계를 거쳤고, 한 global worker pool에서 1/2스레드와 스핀 대기 끔을 맞췄다. 동일 소스의 ORT 재빌드는 미실행이다. 입력 min/max, 정수 변환과 A packing은 후보 단독의 결합 비용으로, Dot Product·zero-point 보정·출력 scale/bias는 후보의 한 경계로 측정했다. 배포 ORT 내부의 이 경계별 벽시계와 물리 대역폭은 미측정이다.

전체 Q2 그래프의 별도 24초 PMU에서는 실제 `b10c::PackedWeights::multiply`가 cycles 표본 4.55%에 나타났다. 사용자 영역 cycles는 207.65억, instructions는 318.10억, L1D와 L2D refill은 각각 2.94억과 2.20억이었다. 이 실행은 저장된 최적화 그래프를 읽으므로 최초 그래프 최적화와 패킹 범위가 배포 원본 그래프의 로딩과 다르다. PMU의 프로세스 총합은 아래의 입력만 비교한 Encoder와 1배속 수치와 별도로 기록했다.

## M=2 연산 선별

실제 원음의 일반 2, 저음량 8, 자연발화 68, 무음·재개 60청크에서 RP5 Encoder cache를 순환시키고 활성값을 추출했다. 네 차원별 실제 가중치 두 개씩을 사용했다. 첫 후보는 16채널 타일에서 정수 누산을 정확히 재현했지만, ARM FP32 출력을 곱셈·덧셈 두 번으로 반올림해 배포 ORT와 달랐다. 속도도 개선되지 않았다.

두 번째 후보는 양자화 결과의 두 행을 4바이트 단위로 동시에 패킹한다. 32채널 weight tile을 초기화 때 만들고, 두 행의 SDOT과 zero-point 보정 뒤 FP32 scale·bias를 ARM FMA로 처리한다. 실제 활성과 양 끝값·0 입력에서 양자화, INT32 누산 및 FP32 결과 3,870,720개를 배포 ORT와 대조해 차이 0건을 확인했다. Host는 동일성 점검에만 사용했다. [구현과 재현](../../experiments/zipformer_b10c/README.md)

| 실제 ARM 1.5GHz, 2스레드, 같은 가중치 반복 | 배포 ORT p50 | Q2 p50 |
| --- | ---: | ---: |
| 2/1536/768 | 55.95µs | 47.43µs |
| 2/2048/768 | 70.32µs | 58.48µs |
| 2/2560/768 | 84.11µs | 73.33µs |
| 2/768/2560 | 92.44µs | 77.50µs |

표는 첫 번째 2스레드 반복의 차원별 첫 가중치다. 나머지 가중치와 두 번째 반복도 JSON에 보존했다. 여덟 가중치를 교대했을 때 2스레드 p50은 두 번의 실행에서 각각 191.85→194.22µs와 199.65→194.04µs였다. 1스레드 교대 p50은 193.82→173.63µs였지만 실제 Encoder의 다른 연산은 운영 설정인 2스레드를 유지했다. 같은 가중치에서 얻은 이득을 전체 Encoder에 적용할 수 있는 수치로 해석하지 않았다.

2/2560/768 예에서 후보의 활성 범위 산출·양자화·교차 패킹 p50은 2.85µs이며 직접 Dot/보정·출력 경계 단일 스레드 p50은 139.56µs였다. 두 직접 측정은 입력을 실제 배열로 반복하며 ORT 출력 할당과 worker 분배를 사용하지 않는다. 이 가중치의 별도 후보 패킹 표본은 1.38ms였다. 배포 ORT와 후보의 세션 생성 시간에는 그래프 분석·초기화도 포함되어 JSON에 따로 남겼다.

## SwooshL

Stack 4 FFN3의 실제 FP32 `[2,1,2560]` 9개 SwooshL 연산을 한 루프로 융합했다. 첫 Eigen 표현식은 RP5 2스레드 표본에서 p50 275µs였다. 두 번째 직접 NEON packet 순회는 90.5µs까지 줄였으나 배포 ORT의 75.8µs보다 느렸다. 유한 FP32 차이 최대는 약 `9.54×10⁻⁷`였고 출력 비트열 차이가 남았다. Exp overflow 분기를 유지한 이 후보는 Encoder에 연결하지 않았다. Swoosh 뒤 양자화 융합의 별도 효과는 미측정이다.

## Encoder와 cache 대조

RP5 배포 ORT가 저장한 최적화 그래프에서 네 차원과 가중치 조건이 맞는 25개 노드만 Q2로 바꿨다. 대상의 원본 INT8 weight 합계는 39,321,600바이트다. 기존 ORT는 다른 노드와 변형된 활성 shape의 fallback을 담당한다. Host에서는 M=1 fallback의 출력도 확인했다. 약 138개의 실제 청크를 같은 활성·입력 cache로 교차 공급한 두 RP5 실행에서 116개 출력 cache와 Encoder 본문 출력이 모두 바이트 단위로 일치했다.

| 같은 cache 입력의 RP5 ORT Run | 배포 ORT p50 / p95 / p99 | Q2 p50 / p95 / p99 |
| --- | ---: | ---: |
| 첫 대조 (ms) | 60.99 / 62.08 / 65.28 | 59.62 / 60.82 / 63.76 |
| 재대조 (ms) | 60.80 / 61.72 / 69.06 | 59.51 / 60.31 / 65.40 |

첫 비교의 guard 복원 메시지가 JSON 뒤에 함께 기록되어 자동 L0 진입이 멈췄다. 첫 Encoder 시험 결과와 원시 파일을 보존했고, 표준 출력과 guard 메시지를 분리해 새 실행에서 다시 검증했다. 위 벽시계는 ORT 세션 호출만 포함하고 Fbank·Decoder·자막은 별도 범위다.

## 전체 추론

| 같은 PCM 공급부터 EOF까지, 각 2회 평균 | V1 | Q2 |
| --- | ---: | ---: |
| 1초, 고속 시간 / RTF | 0.270초 / 0.270 | 0.262초 / 0.262 |
| 3초, 고속 시간 / RTF | 0.678초 / 0.226 | 0.653초 / 0.218 |
| 5초, 고속 시간 / RTF | 1.131초 / 0.226 | 1.113초 / 0.223 |

온도와 반복 순서의 영향을 줄이기 위해 V1→Q2→Q2→V1로 번갈아 실행했다. 워밍업은 측정 밖에 있다. 파일럿의 고속 RTF는 0.2116→0.2064였고, L2·L3의 측정값은 약 0.207~0.211였다. 도전 목표인 RTF 0.18에 미달했다.

| 동일 입력, 고속 자료 | V1 / Q2 CER | V1 → Q2 Decode p95 |
| --- | ---: | ---: |
| L0 Smoke | 본문 CER 미집계 | 67.16→64.60ms |
| L1 파일럿 17개 | 6.60% / 6.60% | 66.33→64.93ms |
| L2 저음량 | 16.79% / 16.79% | 67.16→65.69ms |
| L2 문두 회귀 | 4.11% / 4.11% | 67.49→66.54ms |
| L2 무음 | 본문 CER 없음 | 66.42→65.70ms |
| L2 endpoint | 3.76% / 3.76% | 67.53→65.15ms |
| L3 개발 Common Voice 24개 | 12.13% / 12.13% | 67.13→65.75ms |

각 실행의 치환·삽입·누락, 원전사, native 토큰·음향 좌표와 확정 경계가 같다. 보존한 L4는 튜닝이나 재평가에 사용하지 않았다.

### S1 실제 1배속

동일한 92.94초에 S1과 접두부 자막 기록, 2스레드, 같은 V1 Greedy·endpoint를 사용했다. 원전사는 먼저 발행되고 Kiwi 후처리는 별도 표시 사건으로 기록했다.

| 지표 | V1 | Q2 |
| --- | ---: | ---: |
| 정규화 CER | 4.15% | 4.15% |
| Decode p50/p95/p99 (ms) | 64.40/65.72/71.14 | 62.68/64.75/68.44 |
| CPU 시간 / 4코어 점유율 | 31.14초 / 8.31% | 30.57초 / 8.16% |
| 첫 본문 p50/p95 (초) | 1.046/2.166 | 1.044/2.164 |
| 공통 단어 103개 끝→표시 p50/p95 (초) | 0.635/0.818 | 0.635/0.815 |
| 주석 발화 중 갱신 공백 p50/p95 (초) | 0.300/0.699 | 0.300/0.697 |
| 원음 끝→확정 p95 (초) | 2.020 | 2.017 |
| 요청된 S1의 원본→표시 p95 (ms) | 7.36 | 7.32 |
| 재생 워커 최대 RSS / PSS (MiB) | 738.8 / 728.9 | 769.5 / 759.5 |
| 입력 중 최고 온도 | 70.50°C | 69.40°C |
| 제한·드롭·실패·확정 유실 | 0건 | 0건 |

Q2의 실제 1배속 Decode p95는 1.48%, CPU 시간은 1.84% 감소했다. PSS는 약 30.6MiB 늘었으며 익명 메모리의 차이가 대부분이었다. Q2는 세션에 자체 패킹 결과를 유지한다. 이 대조만으로 B10-B의 30분 PSS 증가 원인이나 커널의 장시간 변화를 판단할 수 없다.

**Q2는 연구 코드와 실제 1배속 비교 기록으로 보존한다.** 1배속 이득이 5% 목표에 못 미치고 메모리 및 별도 실행 자산 비용이 늘었다. 운영은 기존 V1 Encoder와 S1을 사용한다. Q2의 30분 시험은 채택 기준을 충족한 뒤 수행하는 범위로 남겼다.

## B11의 조사 범위

- **최소화한 ORT**는 기존 cache ABI, 정확도 경로와 CPU fallback을 그대로 검증할 수 있다. 빌드 크기·로딩·미사용 EP 제거와 실제 Encoder의 연산 시간은 따로 평가한다. 입력 교체 경계의 중간 버퍼와 실제 150MB급 가중치 접근이 우선 조사 대상이다. [ORT 사용자 정의 연산 API](https://onnxruntime.ai/docs/reference/operators/add-custom-op.html)
- **ExecuTorch/XNNPACK**은 비대칭 INT8 동적 activation과 대칭 INT8 weight의 linear를 지원한다. Zipformer의 PyTorch 경계에서 양자화 scale·반올림, Conv 좌문맥, Gather/마스크/Attention, 116개 cache 입출력의 export 및 실제 delegate coverage를 확인해야 한다. ONNX contrib graph를 그대로 올리는 경로와 구분한다. [XNNPACK 양자화](https://docs.pytorch.org/executorch/stable/backends/xnnpack/xnnpack-quantization.html) · [연산·제약 표](https://docs.pytorch.org/executorch/stable/backends/xnnpack/xnnpack-partitioner.html)
- **ncnn**은 공식 변환 도구 pnnx로 표준 MatMul을 변환할 수 있다. 배포 그래프의 `DynamicQuantizeMatMul`, 동적 상태·마스크·배치 표현과 quantized op의 대응은 미검증이다. 작은 FFN과 하나의 cache layer에서 변환 및 수치 대조를 먼저 수행할 수 있다. [ncnn pnnx 변환 안내](https://github.com/Tencent/ncnn/blob/master/tools/onnx/README.md) · [pnnx 연산 표](https://github.com/Tencent/ncnn/tree/master/tools/pnnx#supported-onnx-operator-status)
- **모델 특화 실행기**는 고정 320ms 상태 표현과 가중치 배치를 함께 조절할 수 있지만, 출력 순서·비트 단위 수치·다양한 endpoint를 유지할 구현 범위가 크다. 실제 하나의 상태 유지 stack에서 ORT 대비 전체 경계 비용을 먼저 대조한다.

## 기록 및 재현

원시는 Host의 `results/optimization/zipformer-b10c-20261202-{01..08}/rp5`에 보관한다. 357개 파일의 SHA-256이 RP5와 일치했다. 실험 후 보드의 CPU 상한은 2.4GHz, governor는 `ondemand`로 복원했다. Studio의 **띄어쓰기 비교 5개**에서 **이전 연구 모델 표시 → Zipformer · INT8 커널 연구**를 선택하면 동일 원음의 저장 자막을 함께 재생할 수 있다. [측정 JSON](zipformer-b10c-20261202.json) · [재현과 원시 회수](../../experiments/zipformer_b10c/README.md) · [Studio 사용법](../../docs/guides/listener.md)
