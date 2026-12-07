# 현재 운영과 검증 상태

## B20 전체 데이터셋과 마이크

RP5 V1.3 1배속 신규 실측 20개 자료, 원음 항목 354개에서 Kiwi 부분 자막 11,062건을 저장했다. 드롭·실패·확정 유실·스로틀링은 모두 0건이었다. 독립 자료는 회귀 및 청취에 사용했고 B15의 동결 FLEURS 40개는 보존했다. Studio 8765는 B19 재사용 4개까지 V1.3 대표 기록 24개를 제공한다. [B20 종합 실측](../results/summaries/zipformer-b20-20261207.md)

Studio에서 RP5 USB 마이크의 V1.3 실시간 자막, 로컬 녹음, 다시 듣기와 WAV·TXT·VTT 내보내기를 지원한다. Host Chrome과 실제 RP5의 디지털 PCM 경로로 검증했다. 보드에 캡처 장치가 없어 물리 USB 입력 시험은 OPEN이다. [마이크 사용 방법](guides/listener.md#rp5-usb-마이크)

브라우저 마이크는 기존 8765 SSH 터널에서 80ms PCM을 보낸다. Host Chrome의 가상 장치와 실제 RP5에서 권한 거부, 순서 복구, 연결 차단, Kiwi 자막과 저장 녹음 재생을 검증했다. 집 PC의 물리 마이크와 네트워크 지연은 OPEN이다. [집 PC 입력 방법](guides/listener.md#집-pc-브라우저-마이크) · [브라우저 검증](../results/summaries/zipformer-b20-browser-mic-20261207.md)

## B19 최종 검증

RP5에서 V1.2와 같은 대표 WAV 5개와 30분 28초 입력을 대조했다. 5개 CER는 4.15%, 30분 CER는 0.97%로 같았고 전사와 확정 범위를 보존했다. 30분 WAV 준비 최대 RSS는 354.9→185.3MiB, 입력 중 최대 워커 PSS는 898.2→897.1MiB였다. 후보는 1시간 6초와 3시간 52초의 반복 입력을 완료했고 드롭·실패·확정 유실은 0건이었다. [B19 최종 실측](../results/summaries/zipformer-b19-20261207.md)

1.5GHz·2코어 affinity·2스레드는 같은 전사를 유지한 최소 CPU 조합이며 대표 5개와 30분 28초로 확인했다. 물리 RAM 최소량과 1.5GHz 미만은 미측정이다. 운영 권장은 검증한 RP5 8GB·4코어 접근·ASR 2스레드다.

## Edge ASR V1.3 운영 구성

RP5 CPU 단독으로 한국어 Zipformer 174M INT8 320ms를 운영한다. CPU Efficient Greedy blank penalty 0.25, 2스레드, ORT 스핀 대기 비활성화, 1.5GHz 상한을 적용한다. 원음은 80ms씩 공급하며 1.2초 trailing blank와 EOF에서 확정한다. sherpa-onnx 2.0.1과 내장 ORT 1.28.2를 사용한다. [V1.3 청취 프로필](../configs/listener_zipformer_b14.toml)은 Decode 후 결과 조회, 공급 로그 압축, 실시간 띄어쓰기를 사용한다. V1.3과 V1.2의 정확한 복구 소스는 각각 `edge-asr-v1.3`, `edge-asr-v1.2` 태그에 있다. V1.1 복구 시점은 `edge-asr-v1.1` 태그에 있다. 확정 전용 V1.0의 독립 검증은 태그 `zipformer-v1-b8`의 커밋 `fb50b0d`에 있다. [배포](guides/zipformer.md#b8-운영-실행) · [장비·런타임](reference/environment.md) · [B8 실측](../results/summaries/zipformer-b8-20261201.md)

| 측정 자료 | V1.0 검증 결과 |
| --- | --- |
| 독립 L4 49개 | 정규화 CER 7.74% |
| 독립 서울 자연발화 13개 | CER 7.03%, 공통 단어 끝→표시 p95 0.869초, 주석 발화 중 갱신 공백 p95 0.701초 |
| 30분 28초 실제 1배속 | 4코어 CPU 9.43%, Decode p95 69.79ms, 최고 68.3°C |
| 30분 지속과 재개 | 열 제한·입력 드롭·실패·확정 유실 0건, 재생 프로세스 RSS 약 843→1,158MiB |

Kiwi 0.25.1과 cong 모델 0.25.0으로 최근 80자와 앞 문맥 24자를 사용해 0.28초 정책으로 실시간 띄어쓰기를 적용한다. 원전사는 먼저 발행한다. 비동기 후처리의 기한은 200ms이며 오류 또는 기한 초과 시 원전사를 표시한다. 짧은 확정은 띄어쓰기와 문말 부호를 처리하고, 512자를 넘는 확정은 이미 적용한 띄어쓰기와 최근 문맥을 이어 쓴다. V1.0의 확정 전용 S0와 V1.1의 0.5초 설정은 비교 및 복구 프로필로 제공한다. [B7 실측](../results/summaries/zipformer-b7-20261201.md) · [B14 장시간 대조](../results/summaries/zipformer-b14-20261204.md)

## 비교 구성과 검증

- CPU B0 Greedy는 기술 회귀 기준이다. CPU Efficient Greedy 0은 탐색 대조, B1-C Beam 8은 정확도와 장문 비용 대조에 사용한다. [Zipformer 설정](guides/zipformer.md) · [B1 실측](../results/summaries/zipformer-b1-20261127.md)
- Hailo H0·A16 Body·H4는 연구 설정이다. A3n의 가속 기록과 초저음량 문두 누락을 보존한다. 마지막 H0 라이브 워밍업은 `Hailo infer 4`로 실패했다. [B4 실측](../results/summaries/zipformer-b4-20261130.md) · [B6-A 실측](../results/summaries/zipformer-b6a-20261130.md)
- B9의 고정 100개에서 V1 CER는 8.99%, Hybrid LIVE가 59.49%, FULL이 15.54%였다. 낭독에서는 FULL이 V1보다 5자 적었고 실시간 운영은 V1을 유지했다. [B9 직접 비교](../results/summaries/hybrid-b9-20261201.md)
- Qwen T·P8과 Hybrid LIVE·FULL은 시스템 수준 비교에 사용한다. Benchmark Studio에서 측정 조건·시계를 확인하고 같은 원음의 저장 자막을 함께 재생할 수 있다. [Studio 사용법](guides/listener.md) · [실험 색인](../results/summaries/README.md)
- E0 개발 자료로 후보를 좁힌다. B8의 L4는 보존된 회귀 증거로 사용한다. 모델·탐색 변경의 일반화 평가는 새 독립 자료를 확보한다. [E0 절차](guides/zipformer-e0.md)

## 이전 실험의 판정

### B10-A~B10-C

- ONNX 단일 스트림 배치 축 후보는 RP5 고속 파일럿 Decode p95가 67.25→67.01ms로 변했습니다. 부분 native 토큰과 일부 최종 오류가 달라져 운영 Encoder는 V1을 유지합니다. [ONNX 실측](../results/summaries/zipformer-b10a-20261202.md)
- 실시간 띄어쓰기는 표기·저음량 5개와 동일한 30분 28초의 지속 입력 대조를 거쳐 운영 표시로 채택했다. S0→S1의 4코어 CPU 점유율은 9.21→9.52%, Decode p95는 68.28→67.81ms였으며 원전사와 CER는 같았다. Studio에서 이전 확정 전용 및 원본과 비교한다. [짧은 자막 실측](../results/summaries/zipformer-b7-2-20261202.md) · [지속 입력 및 캐시 대조](../results/summaries/zipformer-b10b-20261202.md)
- 단일 스트림 캐시 소유권 이전은 청크당 할당 232건·복사 약 5.25MB를 없앴다. 5분 고속 대조에서 처리 시간은 약 1.1% 줄었고 최대 RSS가 낮아지지 않아 기존 배포 wheel을 운영에 유지한다. [캐시 실측](../results/summaries/zipformer-b10b-20261202.md)
- ARM64 M=2 INT8 후보는 Encoder·cache 및 검증 자료의 토큰을 보존했다. 실제 1배속 Decode p95는 65.72→64.75ms였고 PSS는 30.6MiB 증가했다. 5% 성능 목표에 못 미쳐 운영은 V1을 유지하고 동일 원음의 비교 기록을 Studio 연구 메뉴에 둔다. [B10-C 실측](../results/summaries/zipformer-b10c-20261202.md)

### B11과 B12-A

B11 비교 후에도 Edge ASR V1.1의 ONNX Runtime 1.28.2를 유지한다. 실제 가중치 여덟 개를 교대하면 XNNPACK 투영을 사용한 FFN의 p95가 두 반복 모두 증가했다. Stack 4의 사전 할당은 1,071청크의 출력·상태를 보존했고 5분 입력의 스택 p95를 1.10% 줄였다. 실제 1배속 5분 V1.1은 Decode p95 67.26ms, CPU 8.56%였고 접두부 표시 로그는 같은 이벤트의 전체 행에서 85.8% 줄었다. [B11 실측](../results/summaries/zipformer-b11-20261202.md)

B12-A에서 320ms 모델에 80ms 간격으로 PCM을 공급하면 같은 원음의 두 1배속 대조에서 단어 표시 p95가 22~30ms, 발화 중 갱신 공백 p95가 55~60ms 줄었다. native 토큰과 확정은 보존했다. 160ms는 같은 체크포인트로 export하고 RP5에서 실행했으며 파일럿에서 문두 13자 누락이 새로 관측됐다. 기존 Encoder 구조의 다운샘플링은 80ms native 청크를 지원하지 않는다. 80ms 공급과 160ms Encoder는 Studio의 연구 구성으로 비교하며 운영은 V1.1을 유지한다. [B12-A 실측](../results/summaries/zipformer-b12a-20261202.md)

### B12-B · 새 냉각 조건과 짧은 청크

RP5는 팬 케이스·PCIe NVMe의 CPU 단독 구성이다. V1.1의 2.4GHz 상한은 1.5GHz 대비 고속 RTF를 0.214→0.157로 줄였고, 실제 단어 표시 p95의 이득은 18ms였다. 운영 상한은 1.5GHz로 유지한다. 72M 320ms는 더 가볍게 실행됐으나 파일럿 CER가 12.59%였다. 174M 160ms의 Beam 4는 문두와 무음 회귀를 줄였고 문두 CER 9.74%로 320ms의 4.11%와 차이가 남았다. 새 후보는 Studio의 같은 원음 대조에 보존한다. [B12-B 실측](../results/summaries/zipformer-b12b-20261204.md)

### B12-C · 320ms 양자화 대조

RP5의 내장 ORT 1.28.2에서 W4A8이 NEON dot-product를 사용하는 것을 확인했다. Stack 3~5의 가중치를 4비트로 저장한 모델은 자산이 159.68→122.46MB로 줄었지만 저음량에서 문두 16자가 새로 누락됐다. Static INT8은 파일럿 인식률을 유지했고 유의미한 지연 개선은 없었다. 운영은 V1.1을 유지하고 Stack 4의 1배속 대조는 연구 기록에 둔다. [B12-C 실측](../results/summaries/zipformer-b12c-20261204.md)

### B13 · 한국어 자연발화 재학습

RTX 3090에서 320ms 단독 학습과 160·320ms 혼합 학습을 비교했다. 혼합 학습의 320ms는 RP5 파일럿 전체 CER를 6.60→5.38%로 줄였고, 실제 1배속 5개에서는 4.15→5.90%였다. 160ms는 기존 160ms의 문두 오류를 줄였으나 파일럿에서 신규 문두 누락을 보였다. 빈 정답 클립을 추가한 T3는 잡음 허위 확정을 없앴고 문두 정확도는 기준을 넘지 못했다. 운영은 V1.1을 유지한다. [B13 재학습 및 RP5 검증](../results/summaries/zipformer-b13-20261204.md)

### B14 · 실제 표시 지연과 기록 효율

80ms 공급과 Kiwi 0.28초 정책을 통합한 실제 1배속 5개에서 CER 4.15%를 유지했다. 공통 단어 표시 p95는 0.819→0.790초, 실제 발화 중 갱신 공백 p95는 0.700→0.640초였다. 같은 가설을 반복 조회·직렬화하는 비용을 줄였다. 선택적 증폭은 RP5의 저음량 오류를 176→184자로 늘렸고, 0.8초와 1.0초 endpoint는 자연발화에 새 3자 단편을 만들어 보류했다. [B14 실측과 생성 방법](../results/summaries/zipformer-b14-20261204.md)

새 독립 음원 35개의 CER는 두 구성 모두 8.36%였다. 같은 30분 28초 입력에서 최대 PSS가 1,122→967MiB, 공급 진단 로그가 205→52MiB로 줄었다. V1.2의 4코어 CPU는 9.49%, Decode p95는 67.80ms였고 열 제한·드롭·실패·확정 유실은 0건이었다. [B14 독립·지속 결과](../results/summaries/zipformer-b14-20261204.md)

## 보존한 연구 범위

B15는 문맥 재평가와 60Hz 필터를 보류했다. 동결한 독립 FLEURS 40개의 평가 자산은 보존했다. 저음량 문두, 전문용어·고유명사와 실제 마이크·물리 출력 지연은 최종 보고서의 한계에 남겼다. [B15 결과](../results/summaries/zipformer-b15-20261204.md) · [B19 최종 판정](../results/summaries/zipformer-b19-20261207.md)

이전 Qwen·Zipformer 단계의 판정은 개별 보고서에서 확인한다. [실험 색인](../results/summaries/README.md) · [B8 시점 상태 기록](https://github.com/shinjuyeop/edge-asr/blob/zipformer-v1-b8/docs/status.md) · [Qwen 기록](../results/summaries/optimization/README.md)
