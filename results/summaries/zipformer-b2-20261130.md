# Zipformer B2 안정화와 320ms CPU 프로파일

2026-11-30 · RP5 8GB, CPU 상한 1.5GHz, 모델 2스레드 · 기준 `a3b5394`

B0 Greedy는 운영 기준이며 B1-C Beam 8을 정확도와 장문 탐색 비용의 대조로 유지했다. B2에서는 빈 가설 철회와 종료 이벤트를 고치고, 320ms CPU 병목과 Hailo 경계의 자료형·전송량을 실측했다. [B0와 가중치](../../docs/guides/zipformer.md) · [E0 평가](zipformer-e0-20261130.md) · [B3 이식 계획](../../docs/research/zipformer-hailo.md)

## 부분 자막과 종료 계약

Zipformer는 빈 부분 결과를 기존 `result/partial`로 발행한다. 브라우저는 이 결과가 도착하면 같은 구간의 최신 부분 자막을 제거하고 다른 구간과 확정 기록을 보존한다. 빈 endpoint와 EOF에는 `segment_end` 제어 이벤트를 발행한다. 이는 종료한 구간을 다시 열지 않게 하고, 성공 본문과 확정 전사·CER에는 포함되지 않는다. 본문이 있으면 기존 `result/final`이 구간을 종료한다. 발행 순서는 두 종류를 포함해 증가하고, 기존 저장 기록의 빈 부분 결과도 읽는다. 전체 이력과 서버/브라우저의 저장 재생 동작을 보존했다. 종료 집계에서는 Transducer가 이미 보관한 결과 행을 사용해 같은 jobs 로그를 다시 파싱하던 사본을 제거했다.

서울 기록의 72.575초 본문, 72.876초 빈 결과, 74.477초 다음 본문을 사용했다. 이전 1.602초 잔류에 대해 빈 결과의 발행 시점에 이전 부분이 사라지고, 이전 확정과 다음 구간의 본문이 유지되는지 회귀로 검사했다. 대체·종료 이벤트는 별도의 모델 결과가 아니다.

### RP5 실제 1배속

| 입력 | 구성 | 본문 확정 | 빈 endpoint / EOF | 첫 본문 p95 | 원음 끝→확정 p95 | CER |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| L0 33.76초 | B0 | 4 | 6 / 1 | 2.17초 | 2.30초 | — |
| L0 33.76초 | B1-C | 4 | 6 / 1 | 2.18초 | 2.32초 | — |
| L2 endpoint 114.13초 | B0 | 11 | 17 / 1 | 13.38초 | 1.79초 | 14/346 · 4.05% |
| L2 endpoint 114.13초 | B1-C | 11 | 18 / 1 | 13.38초 | 1.80초 | 15/346 · 4.34% |

L0는 기존 E0의 각 58개 본문 이벤트·토큰 스냅샷과 동일했다. 새 종료 제어와 벽시계·이벤트 순번을 분리해 대조했다. L0·L2 네 실행에서 드롭, 모델 실패, 확정 유실, 미종결 부분 구간이 모두 0이었다. L2의 첫 본문 지연에는 재개 원음 앞의 의도된 12초 영점이 포함된다. L0는 빈 정답이 있어 공통 CER가 비어 있다. L4는 보존했다.

## 동일 5초 PCM의 320ms·640ms 처리비

L2 long1의 첫 5초를 같은 100ms 단위로 고속 공급했다. 노드 추적을 켜지 않고 두 번, ORT C API 호출 경계만 한 번, ORT 연산자 trace를 함께 한 번 기록했다. 아래 시간은 모델 로딩을 제외하고 공급부터 EOF까지다. 같은 구성 안에서 네 실행의 최종 본문과 PCM 해시가 일치했다. 640ms 그래프는 기존 174M·CPU 2스레드 설정이며 모델 padding은 1.28초다. 320ms padding은 0.64초다.

| 구성 | 추적 없음 2회 (초) | ORT 호출만 (초) | 노드 trace도 수집 (초) | Encoder / Predictor / Joiner 호출 |
| --- | ---: | ---: | ---: | ---: |
| 320ms B0 | 1.166, 1.171 | 1.262 | 3.219 | 17 / 27 / 136 |
| 320ms B1-C | 1.321, 1.311 | 1.338 | 3.368 | 17 / 136 / 136 |
| 640ms Greedy | 0.810, 0.813 | 0.814 | 1.924 | 9 / 27 / 144 |

| 구성 | Encoder ORT (ms) | Predictor ORT | Joiner ORT | native decode 합 | native decode 중 ORT 밖 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 320ms B0 | 1,139.82 | 4.48 | 17.21 | 1,224.58 | 63.07 |
| 320ms B1-C | 1,069.33 | 56.37 | 27.47 | 1,300.31 | 147.14 |
| 640ms Greedy | 727.95 | 3.82 | 14.15 | 777.05 | 31.13 |

320ms에서는 Encoder 호출 1회가 평균 약 63~67ms, 640ms는 약 81ms였다. 320ms는 계산을 더 자주 하므로 이 입력의 총 벽시계는 더 길었다. 320ms의 5초 진단에서 `feed`가 약 24ms였다. 이는 PCM을 view로 전달하는 어댑터, native `AcceptWaveform`과 Fbank 공급의 합이다. `GetFrames`·특징 복사·상태 stack/unstack은 native decode 내부에 있고 첫 ORT 호출 전후의 경계로 관찰한다. 결과 조회·문자열 생성 합은 1.7~2.6ms, 로그 저장을 끈 부분 이벤트 생성은 약 0.3ms 이하였다. 노드 trace는 계측 오버헤드가 크므로 이 표의 ORT 경계 실행 및 무계측과 분리한다.

추가 5초 대조에서 첫 Encoder ORT 호출 전 native 시간의 합은 B0/B1-C 21.06/21.46ms였다. 마지막 ORT 호출 뒤는 26.98/37.00ms였다. 앞쪽에는 특징 가져오기·복사와 cache stack이, 뒤쪽에는 나머지 탐색·상태 unstack과 결과 저장이 포함된다. 이 구간을 나눴지만 개별 cache 복사나 할당의 단독 시간은 얻지 못했다.

### Encoder 연산자와 Stack

| 구분 | 320ms B0 | 320ms B1-C | 640ms Greedy |
| --- | ---: | ---: | ---: |
| 전체 커널 trace 합 | 141.66 | 141.48 | 162.04 |
| Subsampling | 8.66 | 8.48 | 15.62 |
| FFN | 29.26 | 29.26 | 34.80 |
| Attention 식별분 | 1.01 | 1.02 | 1.16 |
| Causal·chunkwise depthwise | 8.16 | 8.05 | 9.29 |
| Normalization 식별분 | 2.05 | 2.06 | 2.21 |
| 기능을 배정하지 못한 연산 | 92.54 | 92.60 | 98.98 |

단위는 Encoder 호출당 ORT trace 커널 시간 합계의 평균(ms)이다. 병렬 작업과 계측 비용이 들어가므로 앞 표의 벽시계 시간과 더하거나 직접 대입할 수 없다. 역할이 드러나는 명칭만 분류했고, Attention은 확인한 연산의 하한이다. 320ms B0에서 원래 그래프와 고유하게 대응되는 Stack 1~6의 합은 **12.82 / 11.78 / 26.98 / 37.88 / 26.64 / 11.52ms**, 대응되지 않은 부분은 14.04ms였다. 중앙의 Stack 3~5와 FFN이 주요 연산 후보였다.

320ms B0에서 융합 `DynamicQuantizeMatMul` 27.84ms, `MatMulIntegerToFloat` 3.84ms, 분리되어 남은 `DynamicQuantizeLinear` 0.56ms가 관측됐다. 독립 `Cast` 시간은 이 trace에 드러나지 않았고 융합 안의 변환 시간을 따로 꺼낼 수 없었다. `Slice` 10.78ms, `Gather` 7.67ms, `Concat` 7.56ms, `Transpose` 5.39ms에는 cache와 그 밖의 텐서 작업이 함께 들어간다. Encoder의 ORT arena 보유 피크는 약 156.42MB, in-use 피크는 약 155.94MB였다. 이 값은 5초 Encoder trace의 할당 표본이며 전체 프로세스나 장문 arena의 성장 측정 범위와 구분한다.

## 장시간 상태와 기록

업스트림의 배치 1 `StackStates`와 `UnStackStates`는 모두 `Clone` 경로를 사용한다. 모델 상태 shape가 일정하므로 청크마다 복제하는 논리 크기는 합계 약 5.25MB로 고정된다. `GetFrames`는 이미 지난 Fbank 프레임을 버린다. 상태 복제·할당은 CPU 경계 비용 후보다. 고정 크기 증거와 실제 RSS 증가를 함께 보고, 장문에서 Encoder cache의 shape가 커졌다는 결론은 내리지 않았다. [Zipformer 상태 처리](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.1/sherpa-onnx/csrc/online-zipformer2-transducer-model.cc) · [Cat](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.1/sherpa-onnx/csrc/cat.cc) · [Unbind](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.1/sherpa-onnx/csrc/unbind.cc) · [Fbank 소스](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.1/sherpa-onnx/csrc/features.cc)

기존 B1-C 30분의 저장본을 모델 없이 Host에서 구간별로 읽었다. 길어진 전체 가설을 반복 저장해 jobs 로그가 1분 0.10MB, 5분 1.63MB, 10분 6.01MB, 30분 52.47MB였다. 끝에서 `worker.json` 58.82MB와 콘솔 50.93MB도 생겼다. 서버의 compact 이벤트 파싱 보관을 따로 실행했을 때 30분 Host 프로세스 RSS가 17.62→57.00MiB였고, 브라우저 표시 함수를 Node.js에서 실행했을 때 이벤트 보관 heap은 10분 약 4.16MB, 30분 약 35.52MB였다. 렌더러에서 동일한 30분 이벤트 목록을 적용하는 함수의 Host p95는 0.42ms였다. 여기에는 RP5 브라우저나 DOM·오디오·네트워크 렌더링 비용이 포함되지 않는다.

### 동일 연속 PCM의 RP5 길이별 진단

| 입력 / 구성 | 고속 실행 (초) | CPU 시간 (초) | 공급 전→종료 RSS (MiB) | jobs 크기 (MB) |
| --- | ---: | ---: | ---: | ---: |
| long1 57.69초 / B0 | 12.65 | 36.92 | 283.4→288.4 | 0.10 |
| long1 / B1-C | 14.50 | 44.93 | 287.8→294.8 | 0.10 |
| long5 298.86초 / B0 | 66.44 | 193.73 | 301.2→307.2 | 1.62 |
| long5 / B1-C | 82.75 | 256.80 | 303.9→308.9 | 1.63 |
| long10 598.83초 / B0 | 135.28 | 392.98 | 319.5→337.0 | 5.98 |
| long10 / B1-C | 180.30 | 557.84 | 325.7→338.2 | 6.00 |
| long10 / B1-C 부분 이력 미보관 | 181.52 | 561.18 | 324.9→339.4 | 0 |

각 동작은 별도 프로세스이며 공급 전 RSS에는 전체 입력 PCM과 로드한 모델이 들어간다. 모두 한 개의 본문 확정 구간이었다. 마지막 행은 1,428개 이벤트를 생성하되 파일에 쓰지 않고 본문 확정 1개만 남겼다. 최종 전사·PCM·구간은 일반 B1-C와 일치했다. 마지막 30초의 발행 비용 p50은 0.221→0.021ms로 줄었다. 이 대조에서는 주 프로세스의 RSS 증가가 남았다. 부분 이력의 알려진 객체·파일 크기와 모델/할당기의 RSS 변동이 함께 있으므로, 남은 증가량의 출처나 메모리 누수를 확정할 수 없다. 10분 고속 시험에서 85.90~87.55°C와 열 제한 플래그가 관측됐고, 1초 ARM 클럭 표본은 1.5GHz였다. 장문 고속 수치는 실제 표시 속도와 지속 열 성능의 판정에 사용하지 않았다. 기존 30분 1배속을 보존했다. [B1 지속 시험](zipformer-b1-20261127.md#stage-4--30분-28초-지속-대조)

### 장문 Beam에서 늘어난 비용

| long10 native 단계 p50 | B0 처음→마지막 30초 | B1-C 처음→마지막 30초 |
| --- | ---: | ---: |
| Decode | 66.39→67.70ms | 76.36→105.10ms |
| Encoder ORT | 62.05→62.83ms | 62.12→62.41ms |
| Predictor ORT | 0.30→0.33ms | 3.26→3.48ms |
| Joiner ORT | 0.85→0.93ms | 1.53→1.73ms |
| Native의 ORT 밖 | 3.17→3.57ms | 9.30→37.38ms |
| 결과 조회·문자열 생성 | 0.057→0.983ms | 0.058→0.978ms |

Beam은 처음과 끝에 Predictor·Joiner를 각각 청크당 8번 호출했다. 전체 가설을 기록하지 않은 대조에서도 ORT 밖 p50은 9.26→37.51ms였다. Encoder나 Predictor·Joiner 증가보다 ORT 밖의 증가가 컸으며, 기록을 꺼도 같은 추세였다. sherpa-onnx 소스에서 각 프레임마다 활성 가설을 복사하고, 고른 후보에 토큰을 붙인 뒤 전체 토큰열을 문자열 키로 만들어 병합하는 경로를 확인했다. 결과 조회도 현재 결과를 복사하고 토큰을 문자열로 변환한다. [Beam 구현](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.1/sherpa-onnx/csrc/online-transducer-modified-beam-search-decoder.cc) · [가설 병합](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.1/sherpa-onnx/csrc/hypothesis.cc) · [결과 조회](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.1/sherpa-onnx/csrc/online-recognizer-transducer-impl.h)

RP5 1.5GHz에서 같은 소스의 키 생성과 Top8을 사용한 합성 대조를 별도로 실행했다. 세 벡터(토큰·시각·점수) 복사, 키 직렬화, 고정 2,460×8 점수 덧셈과 선택을 분리했다.

| 토큰 길이 | 세 벡터 복사 | 병합 키 생성 | 점수 더하기와 Top8 |
| --- | ---: | ---: | ---: |
| 64 | 0.15µs | 7.69µs | 103.93µs |
| 1,024 | 1.05µs | 113.89µs | 103.72µs |
| 2,560 | 2.02µs | 283.11µs | 103.67µs |
| 7,800 | 6.11µs | 862.68µs | 103.70µs |

키 생성과 복사에서 길이 의존성이 확인됐다. 이 실험은 한 연산을 별도로 반복했다. 실제 스트림의 가설 수·할당 및 문자열 맵 비용, LogSoftmax·점수 합산·선택, 상태 unstack의 개별 비중은 현재 wheel에서 분리하지 못했다. 장문 개선에서는 이 구간의 이름별 계측을 사용해 원인을 더 좁힐 수 있다.

## 그래프와 Hailo 경계

고정 리비전의 실제 320ms Encoder에서 배치 1 입력은 FP32 `x [1,45,80]`이고, 결과는 FP32 `encoder_out [1,8,512]`다. 45개 특징 프레임 중 32개를 전진한다. Encoder 호출 빈도는 3.125회/초다. 19개 층에 key·nonlinear attention·value 2개·Conv 좌문맥 2개씩 114개, subsampling cache와 INT64 `processed_lens`를 합해 상태 입력·출력이 각 116개다. 한 방향 상태는 **2,625,032바이트**, 상태만 왕복 약 **16.41 MB/s**다. 특징과 encoder 출력까지 합하면 **16.50 MB/s**다. ONNX에는 `MatMulInteger` 344개와 `DynamicQuantizeLinear` 312개가 있었다. Host ORT에서 영점 상태와 4회 갱신한 상태의 실제 shape를 따로 확인했다. [텐서 목록과 경계](zipformer-b2-encoder-20261130.json)

| Stack | 층 | 내부 입출력 `[T,N,C]` | 한 방향 상태 바이트 |
| --- | --- | --- | ---: |
| 1 | 2 | [16,1,192] | 422,912 |
| 2 | 2 | [8,1,256] | 274,432 |
| 3 | 4 | [4,1,512] | 540,672 |
| 4 | 5 | [2,1,768] | 542,720 |
| 5 | 4 | [4,1,512] | 540,672 |
| 6 | 2 | [8,1,256] | 274,432 |

층별 key와 value는 이전 토큰 문맥에 의존한다. Convolution은 causal과 chunkwise depthwise 연산을 사용한다. 고정 입력의 첫 Conv 묶음은 상태가 없고, 전체 subsampling은 FP32 `embed_states [1,128,3,19]`를 입출력으로 사용한다. FFN 단독 경계는 FP32 활성값만 입출력하며 두 projection과 그 사이 Swoosh를 포함한다. 넓은 Encoder 경계는 동적인 shape/mask, Slice·Gather, Softmax, 정규화와 상태 반환을 가진다. 전송량은 Host에서 확인한 **논리 FP32 입력과 출력의 합**이며, 실제 패킹·큐·DMA·동기화나 장치 양자화 포맷은 B3에서 측정한다.

| 후보 | 한 청크 왕복 | 3.125회/초 | 320ms B0 trace 식별분 | 구현·수치 위험 |
| --- | ---: | ---: | ---: | --- |
| A · Conv stem | 199,232 B | 0.623 MB/s | 3.03ms | 상태 없음. 다만 중간 FP32 [1,128,19,19]로 커지고 Swoosh를 지원 표현으로 다뤄야 함 |
| A · 전체 subsampling | 85,056 B | 0.266 MB/s | 8.66ms | [16,1,192] 출력과 작은 stream cache. 레이아웃·좌문맥·Swoosh와 projection 수치 검증 필요 |
| B · FFN 한 블록 | 24,576 B (Stack 1), 12,288 B (Stack 4) | 0.077 / 0.038 MB/s | 0.39 / 0.61ms | 고정 shape와 상태 없는 경계. Swoosh·양자화·레이아웃 필요. 떨어진 FFN을 각각 부르면 호출 비용이 누적 |
| C · 첫 depthwise core | 59,904 B | 0.187 MB/s | 0.24ms | causal·chunkwise 경계와 새 Conv 상태 반환. state padding·group 변환에 따른 오차 가능 |
| D · 첫 Stack 전체 | 884,928 B | 2.765 MB/s | 12.65ms | 12개의 cache 입출력과 mask·shape용 입력. 절약 가능한 영역은 넓고 동기화·정밀도 위험이 가장 큼 |

Host에서 기존 INT8 배포 그래프 안의 FP32 Conv stem(59노드)을 따로 잘라 ONNX checker와 ORT로 검증했다. 영점과 합성 입력에서 완전 그래프의 경계 출력과 최대 절대 차이는 0이었다. Hailo DFC 3.34.0의 `hailo8l` 파서는 첫 Conv의 고정 경계 `[1,1,45,80] → [1,8,43,80]`를 파싱해 HAR를 생성했다. 전체 stem은 DFC가 Swoosh 표현을 변환한 뒤 Clip의 비상수 입력을 처리하는 경로에서 실패했다. 이 결과는 사용한 파서·형식에 한정된다. 파티션 내 활성화·정규화·동적 양자화는 FP32 경계를 확보한 뒤 후보별 지원을 검증한다. [Hailo DFC 문서](https://hailo.ai/developer-zone/documentation/dataflow-compiler-v3-34-0/) · [ONNX Runtime 계측 문서](https://onnxruntime.ai/docs/performance/tune-performance/profiling-tools.html)

Trace 식별분은 후보의 원래 그래프와 일치한 커널의 시간 합계다. A 전체는 작은 상태와 관측 비용의 균형으로 첫 가속 후보에 뒀다. B는 단일 FFN 블록의 절약 폭이 작아 여러 연산을 연속 파티션으로 묶을 때 우선도가 높아진다. C 단독은 연결 복잡도 대비 관측 비용이 작고, D는 큰 왕복과 여러 자료형을 감당해야 한다. NPU 절약량과 수치 정확도는 B3 장치 대조에서 결정한다.

게시자의 고정 리비전은 INT8 ONNX와 PyTorch `epoch-99.pt`를 배포한다. Host에 체크포인트를 받아 공개 SHA-256 `55aadb7d30adfd3e51bdca3ffbbaff9889be4acba45a2fc12455b492f25bb85a`를 확인했다. 아카이브의 989개 모델 텐서, FP32 원소 155,712,398개를 확인했다. 첫 세 Conv의 가중치·편향 6개는 INT8 배포 그래프에 남은 FP32 값과 모두 일치했다. 전체 FP32 ONNX는 게시 목록에 없어 B3에서 모델 구성과 exporter를 고정한다. 첫 Conv를 B3의 파서·장치 왕복 대조로 먼저 사용하고, 전체 subsampling과 상태 없는 FFN 블록으로 넓힌다. Calibration에는 개발 PCM의 초기 영점·진행 중 상태를 모두 포함한다. [게시자 모델 자산](https://huggingface.co/kangkyu/icefall-asr-ko-streaming-zipformer-174m/tree/f0e73b1653c3ea75898c6d949dd71c690c9121da) · [B3 절차](../../docs/research/zipformer-hailo.md)


## 검증과 자료 회수

- 1배속 L0/L2는 `e9082ab`, 짧은·긴 진단은 `247cb03`에서 실행했다. 초기 고속 진단은 프로세스가 모두 종료 코드 0과 완성된 프로파일을 남겼고, 열 가드가 계측기의 PID를 읽지 못해 주소 공간 상한을 독립 확인하지 못했다. 시작 시 PID·상한을 기록하도록 고친 `8e4d233`에서 짧은 B0/B1-C 추가 계측의 가드 확인이 통과했다. 같은 커밋에서 B1-C L0를 다시 1배속으로 실행해 확정·토큰·58개 본문 이벤트가 E0와 일치했고 드롭·실패·유실은 0이었다.
- Host 전체 회귀 검사 526개에서 실패 0건 및 환경에 따른 건너뜀 4건, 자막 Node 검사 9개 통과. RP5는 sherpa-onnx 2.0.1과 내장 ORT 1.28.2를 사용했다. [초기 안정화 CI](https://github.com/shinjuyeop/edge-asr/actions/runs/46360636499) · [프로파일 코드 CI](https://github.com/shinjuyeop/edge-asr/actions/runs/46360801622)
- RP5 원시 파일 272개를 `results/optimization/zipformer-b2-20261130-01/rp5/`로 회수하고 상대 경로별 SHA-256을 검증했다. 목록 `board-raw.sha256`의 SHA-256은 `608e258dffc38d4a5bc228148c185612278ae06d3eafc5741ff7d6260dfbbd7f`다. 같은 실행 ID의 `host/`에 측정 집계, 그래프 검사, 검증한 첫 Conv ONNX와 DFC 파싱 HAR를 보존했다. CPU 상한 2.4GHz와 `ondemand`를 확인했다. 기존 8765 청취 프로세스는 유지했으며 새 청취 프로세스의 시작부터 동기화한 코드를 사용한다.
