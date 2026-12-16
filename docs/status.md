# 현재 운영과 검증 상태

[패키지 1.3.1](../CHANGELOG.md)은 설치·진단·인수인계용 변경을 포함합니다. 추론과 자막의 운영 기준은 V1.3으로 유지합니다. 과거 실험의 패키지 버전과 복구 태그도 그대로 보존합니다.

[최신 main의 변경 사항](../CHANGELOG.md)과 버전별 실측은 구분해서 확인하세요. 새 장비는 [첫 실행 목록](../configs/zipformer/quickstart.toml)을 사용하고 기존 장비의 과거 기록은 [연구용 목록](../configs/zipformer/comparison_collection.toml)에서 엽니다.

## Edge ASR V1.3 운영 구성

RP5 CPU에서 공개 한국어 Zipformer 174M INT8과 sherpa-onnx 2.0.1·내장 ORT 1.28.2를 사용합니다. 모델은 [CPU Efficient Greedy 0.25](../configs/zipformer/cpu-efficient-blank025.toml)이며 2스레드·ORT 스핀 대기 끔·1.5GHz 상한으로 운용합니다. 80ms PCM을 공급하고 320ms native Encoder 상태를 이어 갑니다. 1.2초 trailing blank와 EOF에서 확정합니다.

[Studio 운영 프로필](../configs/listener_zipformer_b14.toml)은 Decode 후 결과 조회, 공급 기록 압축, Kiwi 부분 띄어쓰기를 적용합니다. Kiwi 0.25.1/cong 0.25.0이 최근 80자와 앞 문맥 24자를 0.28초 정책으로 후처리합니다. 원전사가 먼저 발행되며 후처리는 200ms 기한을 사용합니다. 짧은 확정에는 문말 부호를 적용하고, 512자를 넘는 확정에는 최근 문맥과 기존 띄어쓰기를 이어 씁니다. [시스템 구조](reference/architecture.md) · [장비와 런타임](reference/environment.md)

| 기준 | 경로 또는 태그 |
| --- | --- |
| 운영 실행 | [V1.3 프로필과 CLI](guides/zipformer.md#b8-운영-실행) |
| 운영 복구 | `edge-asr-v1.3` (`97f2dbf`) |
| 직전 복구 | `edge-asr-v1.2` (`eee69db`) |
| 이전 복구 | `edge-asr-v1.1`, 확정 전용 V1.0은 `zipformer-v1-b8` (`fb50b0d`) |
| Zipformer 기술 회귀 | [B0 Greedy](../configs/zipformer/b0.toml) |
| Qwen 기술 회귀 | [GGUF 연속 입력](../configs/gguf_realtime.toml) |

[설치 확인과 복구](guides/deployment.md#설치-확인과-복구) · [공유 설정 색인](../configs/README.md)

## 새 장비 설치 검증

[새 설치 방법](guides/setup.md)과 [인수인계 체크리스트](guides/deployment.md#인수인계-체크리스트)를 제공합니다. 2026-12-16에 Linux x86-64 Host의 별도 작업 폴더에서 Python 3.11.14·3.12.12·3.13.10으로 설치하고, 첫 실행 프로필의 설정으로 공식 WAV 한 개를 1배속으로 처리했습니다. 세 환경 모두 Kiwi 확정 자막이 배포처 전사와 일치했습니다. Host에서 Studio 서버의 목록 응답과 재설치 시 자산 재사용, 해시 불일치 시 원본 보존도 확인했습니다.

패키지 1.3.1은 Python 3.11 Host에서 새 설치와 wheel 버전 일치, Studio 목록 응답, 포트 충돌 감지 및 RP5가 없을 때 장비 검사 실패를 확인했습니다. RP5 권한·저전압·클럭 조건은 Host 모의 검사로 확인했습니다.

같은 날 기존 RP5에 별도 clone과 Python 3.13.5 전용 환경을 만들고 패키지 1.3.1을 설치했습니다. Studio의 공식 WAV 라이브와 브라우저 마이크 API 디지털 입력에서 각 1회씩 실제 1배속 추론을 마쳤습니다. 확정 자막 일치, 실패·입력 드롭 0건, 원본 PCM과 녹음 일치, CPU 상한 복원을 확인했습니다. 새 OS 설치, 물리 마이크 수음과 브라우저 조작은 이 시험에 포함하지 않았습니다. [새 설치 실측과 기록](../results/summaries/studio-1.3.1-rp5-20261216.md)

[리팩터링 후 RP5 회귀 검사](../results/summaries/studio-1.3.1-rp5-20261216.md#리팩터링-후-rp5-회귀-검사)에서는 별도 목록과 준비한 WAV 트랙의 워밍업 PCM이 일치했습니다. 두 WAV 실행과 디지털 마이크 입력에서 모두 공식 예제의 자막을 확인했습니다.

아래 RP5 실측은 기존 연구 환경의 결과입니다.

## RP5 검증 근거

- B19의 V1.2↔V1.3 대조에서 대표 WAV 5개의 CER는 4.15%, 30분 28초는 0.97%였고 native 전사와 확정 범위를 보존했습니다. 1시간 6초와 3시간 52초 연속 입력, 연속 실행 뒤 정상 재개, 1.5GHz·2코어 affinity·2스레드 동등성을 확인했습니다. [B19 최종 실측](../results/summaries/zipformer-b19-20261207.md)
- B20은 신규 1배속 20개 자료의 원음 항목 354개에서 Kiwi 부분 11,062건·확정 386건을 기록했습니다. 입력 드롭·실패·확정 유실·열 제한은 0건이었습니다. Studio는 B19 재사용 4개를 포함한 V1.3 대표 24개와 전체 색인 188개를 제공합니다. 독립 표본은 회귀·청취에 사용했고 B15의 동결 FLEURS 40개는 보존했습니다. [B20 데이터셋 실측](../results/summaries/zipformer-b20-20261207.md)
- B20에서 RP5 워커에 디지털 PCM을 넣어 자막·녹음·내보내기를 확인했습니다. 12월 10일에는 RP5에 USB 마이크를 직접 연결해 V1.3에서 36.08초와 32.16초의 녹음과 자막 확정을 확인했습니다. 두 실행에서 입력 드롭·하드웨어 오버런·추론 호출 실패는 모두 0건이었습니다. [물리 USB 마이크 실측](../results/summaries/zipformer-usb-mic-20261210.md)
- 브라우저 마이크는 개발 PC Chrome 가상 장치와 실제 RP5에서 권한 거부, 순서 복구, 연결 단절, Kiwi 자막과 녹음 PCM 일치를 확인했습니다. 집 PC 물리 마이크가 회사 개발 PC를 경유해 RP5에서 자막을 표시하는 동작은 사용자가 직접 확인했습니다. [마이크 사용](guides/listener.md#집-pc-브라우저-마이크) · [B20 USB 경로](../results/summaries/zipformer-b20-20261207.md#운영-studio와-녹음) · [브라우저 통합 실측](../results/summaries/zipformer-b20-browser-mic-20261207.md)

## 검증 범위와 남은 한계

| 항목 | 확인 범위 |
| --- | --- |
| RP5 USB 마이크 음질 | 두 녹음 모두 클리핑 관측. 입력 레벨·거리별 음질 및 정확도는 미평가 |
| 집–회사 네트워크 지연 | 집 PC 물리 마이크의 기능 확인 완료. 정량 지연 미측정 |
| 물리 ADC·화면 출력 지연 | 캡처 프레임·서버 발행·DOM 적용 시각까지만 관측 |
| 최소 물리 RAM | 메모리 컨트롤러 미위임으로 제한 시험 보류. 검증 보드는 RP5 8GB |
| 1.5GHz 미만 CPU | 보드 커널이 하위 클럭 단계를 노출하지 않아 미측정 |
| 장시간 메모리 증가 원인 | 워커 PSS와 익명 메모리 증가를 관측. 세부 할당 원인 미귀속 |
| 띄어쓰기 공백 F1 | 원전사 본문·revision 연결과 표시 지연을 검증. 공백 F1 미집계 |

[CPU·메모리 검증 범위](../results/summaries/zipformer-b19-20261207.md#최소-cpu-조건) · [표시 검증 범위](../results/summaries/zipformer-b20-20261207.md#실시간-띄어쓰기와-단어-시간축)

이전 Qwen·Hailo·Zipformer 후보는 보존 실험의 설정, 실행 절차와 당시 보고서를 따릅니다. [연구 과정](research/README.md) · [실측 색인](../results/summaries/README.md) · [이전 문서](archive/model-comparison/README.md)
