# Studio 1.3.1 새 설치와 RP5 실행 확인

2026-12-16에 기존 Raspberry Pi 5에서 연구용 작업 폴더와 분리한 **새 Git clone과 새 가상환경**으로 시험했습니다. OS와 시스템 패키지, 계정 권한, pip 캐시는 기존 보드의 것을 사용했습니다. OS 초기 설치는 시험 범위에서 제외했습니다.

## 설치 조건

- [검증 소스 dcd7a2d](https://github.com/shinjuyeop/edge-asr/commit/dcd7a2dc6aaacb8c07f5b5b2daf0fb3b5e0fe68a) · 두 워커 모두 작업 트리 변경 없음
- Raspberry Pi 5 Model B Rev 1.0 · aarch64 · Python 3.13.5 · 전용 `.venv-studio`
- NumPy 2.4.6 · sherpa-onnx/core 2.0.1 · kiwipiepy 0.25.1 · kiwipiepy-model 0.25.0 · tqdm 4.67.1
- [운영 모델](../../configs/zipformer/cpu-efficient-blank025.toml)과 [첫 실행 프로필](../../configs/listener_quickstart.toml) 사용. `bash install.sh`에서 패키지, 모델 4개, 공식 WAV 및 Kiwi 검사를 통과했습니다. `bash start.sh --check-rp5`와 `bash start.sh`를 순서대로 실행했습니다.

## 측정 범위와 결과

Host의 HTTP 클라이언트가 SSH 터널로 RP5의 8765 Studio 서버를 호출했습니다. 첫 실행은 공식 예제 WAV의 1배속 라이브 재생입니다. 두 번째는 같은 PCM을 80ms 단위로 1배속 전송한 브라우저 마이크 API 시험입니다. 각 실행을 완료하고 CPU 상한 복원을 확인한 뒤 다음 실행을 시작했습니다.

| 관측 항목 | WAV 라이브 | 디지털 마이크 입력 |
| --- | ---: | ---: |
| 원음 길이 | 3.5265초 | 3.5265초 |
| 워커 입력 길이 | 5.5265초 | 3.5265초 |
| 부분 / 확정 수 | 9 / 1 | 8 / 1 |
| 트랙 시작 → 첫 자막 발행 | 1.186초 | 1.187초 |
| 본문 갱신 사이 최대 공백 | 0.321초 | 0.372초 |
| 인식 구간 끝 → 원전사 확정 | 0.068초 | 0.272초 |
| 최종 CER (`ko_cer_v1`) | 0/16자 | 0/16자 |
| 실패 / 입력 드롭 | 0 / 0 | 0 / 0 |
| 실행 중 열 계측의 제한 플래그 | 모두 0 | 모두 0 |

WAV 경로에는 2초의 여백이 포함됩니다. 시간은 워커의 `first_visible_caption_from_track_start_s`, `content_updates.interval_s.max`, `final_from_owned_end_s`에서 가져왔습니다. 화면 출력 시각은 측정하지 않았습니다. 같은 예제를 워밍업에 사용하므로 이 표는 설치 확인에만 사용합니다. 두 경로의 성능 비교나 일반 한국어 정확도 평가에 사용하지 않습니다.

두 실행에서 Kiwi 확정 자막은 “그는 괜찮은 척하려고 애쓰는 것 같았다.”였습니다. 마이크 API로 전송한 56,424프레임을 녹음 WAV에서 다시 읽어 바이트 단위로 대조했습니다. CPU 상한은 실행 중 1,500,000kHz였고 각 실행 뒤 2,400,000kHz와 `ondemand`로 복원됐습니다. USB 장치 목록은 확인했습니다. 물리 마이크 수음과 실제 브라우저의 권한·표시는 이번 시험에 포함되지 않았습니다.

## 재현과 기록 보관

[설치 및 진단](../../docs/guides/setup.md#서버를-열지-않고-진단하기)과 [공식 예제](../../src/edge_asr/tools/data/official_sample.py)를 참고하세요. 아래 실행의 입력 정보와 원시 결과 32개를 Host로 회수하고 상대 경로별 SHA-256 일치를 확인했습니다.

| 실행 ID | worker.json SHA-256 |
| --- | --- |
| `listen-20261216-162352-8bcb74` | `a9e95b29e445c9ca35076df9c6e5ccf20ef2b624d2773b231577ba9d3f43b8bd` |
| `microphone-20261216-162417-2c9022` | `b1155e18fbdaedb5adcbaf4d3e97e371e32f72556428cb190f29b07032659d9c` |

Host의 로컬 보관 경로는 `results/maintenance/studio-1.3.1-rp5-20261216-01/`입니다. `rp5/`에서 `sha256sum -c ../board.sha256`으로 검산할 수 있습니다. 공개 저장소에는 요약만 포함합니다.
