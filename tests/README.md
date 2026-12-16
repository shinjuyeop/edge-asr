# 테스트

`common/`은 재사용 기반, `qwen/`은 Qwen 어댑터·단독 도구, `legacy/`는 이전 비교·자막·병합을 검사합니다. 세 폴더를 모두 검색하는 기존 명령을 유지합니다.

M1 Zipformer 반복 프로브 검사는 `legacy/test_benchmark_zipformer.py`에 있습니다. [Host CI](../.github/workflows/host.yml)는 새 clone에서 아래 회귀·Ruff·보존 검사와 공유 TOML 검사를 실행합니다. 현재 로컬 환경은 [환경 기록](../docs/reference/environment.md)을 확인합니다.

Host에서 코드 계약을 확인하고 RP5에서 같은 테스트와 필요한 실제 추론을 검증한다. 단위 테스트는 가짜 ASR/VAD·임시 WAV·실제 spawn/큐를 사용한다. 외부 데이터를 다운로드하거나 RP5에 접속하지 않는다. 통과가 실제 모델 정확도·냉각·마이크·UI 성능을 뜻하지 않는다.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
ruff check src tests scripts native
ruff format --check src tests scripts native
sha256sum -c experiments/m1_zipformer/SHA256SUMS
bash -n scripts/deploy_rp5.sh
```

| 영역 | 주요 테스트 | 확인하는 계약 |
| --- | --- | --- |
| 평가·어댑터 | `test_evaluation*.py`, `test_sensevoice.py`, `test_qwen3*.py`, `test_cli.py` | 모델1회 로딩·발화별 상태·미지원 모드·정규화/CER·재채점·실패 보존·Qwen 입력 예산/자산 고정/잘림 거부 |
| 입력·동시 실행 | `test_streaming.py`, `test_concurrent_probe.py`, `test_online_vad.py` | 독립1배속 입력·유한 큐·실제 드롭·PCM/원본 좌표·결과 수신·자식 회수 |
| Qwen 단독 부분 전사 | `qwen/test_realtime.py`, `qwen/test_caption_stability.py` | 추론 중 입력 지속·도착 프레임만 사용·최신 부분 요청 교체·최종 큐 초과·실패 포함 CER·접두부 재표시 보류/실제 수정 허용·문자 철회와 정답 정확도 구분·기존 원시 덮어쓰기 거부 |
| 자막 | `test_captions.py` | 원문 분리·늦은 반환·중복/해시 오류·stdout 실패·저장 원시 재집계 |
| 병합 연구 | `test_merging.py`, `test_segment_merge.py`, `test_token_alignment.py`, `test_token_splice.py` | 정답 비의존·문자/음성 소유권·후보 보류·앵커/접두부 오류·복사 보존 |
| VAD·구간 | `test_segmentation.py`, `test_segmented_accuracy.py`, `test_vad*.py` | 문맥/구간 상한·연속 확률·실패·주석/미확정 정답·모델 없는 채점 |
| 데이터 | `test_kss_subset.py`, `test_public_vad*.py` 등 | 출처/해시·원본 보존·형식·보류 표본·결정적 파생 입력 |
| 계측·열 | `test_runtime_diagnostics.py`, `test_thermal_policies.py`, `test_cooling.py`, `test_load_probe.py` | native/Python ORT 구분·공통 계측 경계·예외 시 fd2 복원·CPU/RSS/TID·열 제한·실패 영수증 |
| 구조·보존 | `test_project_structure.py`, `test_consolidate.py` | 의존 방향·지연 import·문서 링크·원시/환경 보존·통합 충돌/복원 |

Linux 프로세스 검사는 해당 환경에서, 합성 ffmpeg 변환 검사는 도구가 있을 때 실행한다. skip 수와 이유를 함께 읽는다. 실제 RP5 모델 실행과 원시 보존 검사는 [검증 기록](../results/summaries/README.md)에 별도로 남긴다. 리팩터링은 기존 원시의 재집계 일치와 CLI 호환성을 확인하고 새 실행은 별도 ID로 보존한다.

ORT 계측의 native mock은 `EDGE_ASR_ORT_HEADERS`에 별도 공식 1.28.2 헤더 경로를 지정하고 g++가 있을 때 실행합니다. [빌드·검사 안내](../native/README.md). 지정하지 않으면 해당 검사 1개만 이유와 함께 skip하며 Python 경계/실패 검사는 실행합니다. 실제 ASR 추론과 구분합니다.

GGUF의 선택적 C++ 문법 검사에는 `EDGE_ASR_LLAMA_SOURCE`를 고정 upstream 소스 경로로 지정합니다. 어댑터의 C ABI 모의 검사는 native 없이 실행하며 자산/바이너리 해시·같은 PCM 전달·원문 보존·잘림/반복/UTF-8 실패를 확인합니다. 실제 GGUF 로딩·정확도·처리 시간은 RP5 실행으로만 검증합니다.

같은 헤더 옵션의 `qwen/test_kernel_trace.py`는 모의 ELF 라이브러리를 실제 로컬 로딩하고 `LD_PRELOAD` 호출 전달·3작업자 단계 전파·중첩 변환의 중복 제외·집계 초기화/끔·실행 중 초기화 거부를 확인합니다. 모델을 로딩하지 않으며 RP5 커널 선택/성능 검증과 구분합니다.

`qwen/test_fixed100.py`는 고정 선정의 입력 순서 독립성·화자 할당량·정규화 중복 제외·할당량 부족 거부·원본 해시·tar 경로/링크·FLAC 형식 검사를 수행합니다. 기존 ffmpeg가 있으면 합성 PCM의 실제 변환·원음 보존·프레임 불일치 거부도 확인합니다. 공개 데이터 다운로드나 ASR 추론은 하지 않습니다. 실제100개 파일의 준비·검증은 [별도 기록](../results/summaries/optimization/fixed100-preparation-20261109.md)에 남깁니다.

`common/test_longform.py`는 긴 발화 선정에서 면접자/불명확/개인정보/미지원 태그 포함 후보 거부, 완전한 발화 라벨·간투사 보존, 결정성·할당량 부족 거부, 기존100개 정답 제외·낭독 화자 분리, 정확한 PCM 프레임 절취를 검사합니다. 실제 준비한12개 WAV의 검증 범위는 [긴 발화 안내](../docs/research/longform.md)를 따릅니다.

`qwen/test_q8_gemv.py`는 모델 없는 ELF 라이브러리로 선택 Q8 GEMV의 기본 전달·미지원 모드 거부·실행 중 초기화 거부·호출 집계를 확인합니다. ARM 수치 동등성이나 실제 추론 성능은 보장하지 않으며 RP5에서 별도로 검사합니다.

`qwen/test_convolution.py`는 선택 합성곱 자산 해시·preload 누락/혼합·미로드·호출 수락 실패를 검사합니다. 어댑터는 성공과 native 실패 모두 선택 경로 기록을 보존합니다. `test_conv_sgemm.py`의 Host ELF 검사는 1~6청크 모의 shape·기본 전달·호출 중 초기화 거부를 다루며 실제 FP16 동등성은 RP5 별도 실행에서 확인합니다.

원음별 기록 재생은 `test_listener.py`에서 Node.js가 있을 때 `listener_review.mjs`를 실행합니다. 화면 제어 `web/listener.mjs`를 직접 import하고 버튼·모의 HTTP/오디오 시계로 오디오 끝과 늦은 확정 시각의 분리, 다음 음원 오디오 차단, 자동 멈춤·다음/되감기·연속/라이브 전환, 경계를 넘는 전사 보존을 검사합니다. 소스 문자열 절취·코드 주입은 사용하지 않습니다. Node.js가 없으면 해당 검사만 사유를 표시해 생략하며 실제 화면·음향 출력 검증과 구분합니다.

공유 `configs/listener*.toml`은 로컬 자산이 없는 임시 루트에서 기존 `replay_args()`·`argument_parser()`로 전부 파싱하고, 참조 모델 TOML이 Git 추적 대상이며 평가 설정 검사에 통과하는지 확인합니다. 모델·음원 누락과 설정/옵션 오류를 구분하며 실제 로딩은 하지 않습니다. HTTP 검사는 모든 정적 자산과 JS/MJS MIME을, 구조 검사는 package-data 포함 조건과 Git이 추적하는 Markdown의 로컬 파일·이미지·디렉터리·제목 링크를 확인합니다. CI는 실제 wheel을 만들어 각 청취 자산 바이트를 소스와 대조합니다.

`test_realtime.py`는 정상/실패/취소·숨긴 결과의 CER·실패 수·지연 집계 분모와 집계 도중 오류 시 앞선 지표 보존을 검사합니다. 완료 직후 지표와 `session.close()` 뒤 상태 수집을 분리하며 예외 경로에 완료 점수를 만들지 않습니다. `test_fixed100.py`는 합성 Zeroth archive의 457개 원음·전사·프레임·순서 및 원본 바이트 보존을 추가 확인합니다. 준비 도구의 기존 실패 산출물 보존/정리 정책과 실제 ffmpeg PCM 검사는 유지합니다.

연속 수정 정책은 `qwen/test_continuous.py`에서 제어 가능한 모델·시계로 3회 이후 갱신, 최신 범위 한 개와 실행 시 snapshot, 완료 알림만으로 재실행, 동일 범위 재시도 방지, final 우선/EOF, 빈 partial 복구, 수정·삭제·낡은 revision 거부, 열 히스테리시스/결측을 검사합니다. `listener_review.mjs`는 연속 문맥 유지와 revision 보호도 검사합니다. 모델 없는 검사이며 RP5 성능·실제 브라우저 출력 검증과 구분합니다.

지속 부하 선택 정책은 열 감속/저전압/결측/예외 고온 구분, 첫 요청과 후속 새 음성량, 실패·취소·확정 비용의 합산 및 구간 간 유지, 긴 비용 추정에서도 종료 예약 상한, 입력 없이 대기 만료로 실행, 최종 취소 유예를 추가 검사합니다. 기존82/78°C 정책의 회귀 검사도 유지합니다.

정규화 전 특징 캐시는 `qwen/test_feature_cache.py`의 독립 C++ 검사로 반사 경계 재계산·증가한 전체 최대값 정규화·비트 동등성 실패 시 원래 출력 복귀·설정/오류 무효화·메모리 상한을 검증합니다. 실제 RP5 함수 interposition과 전사/token 동등성·비용은 별도 검사입니다.

`qwen/test_audio_windows.py`는 창 경계·짧은 잔여 음성·PCM 변경·입력 축소·실패 뒤 초기화에서 캐시/재계산 출력이 같은지 합성 encoder로 검사합니다. 부분 설정이 확정/일반 호출로 새지 않는 ABI 수명도 확인합니다. 실제 Qwen 출력·ARM 성능은 별도 RP5 측정 대상입니다.

`qwen/test_token_draft.py`는 실제 C++ 후보 상태 정책을 causal KV/logits 모의 실행에 연결합니다. 후보 없음·전체 일치·모든 위치 불일치·잘못된 긴 후보·EOG·출력 상한과 묶음1/2/4/8을 대조해 출력과 KV rollback을 확인합니다. 모델 없는 검사이며 RP5의 수치 동등성/비용은 별도 진단입니다.

`qwen/test_token_drafts.py`는 Python 전달 수명의 같은 구간·시작점·앞선 revision·도착 범위·VAD 과거 종료점 보정·후보 소모·오류와 종료 초기화를 검사합니다. `test_qwen3_gguf.py`는 불완전 UTF-8의 협력적 취소 뒤 토큰 후보 전달과 원시 실패 보존을, `test_continuous.py`는 작업 메타데이터의 복사와 부분/확정 순서를 확인합니다. 실제 모델의 정확도나 성능은 보증하지 않습니다.

`qwen/test_token_trace.py`는 실제 C++ 진단의 원시 점수 보존·선택/경쟁 토큰·동점·NaN/무한대·잘못된 토큰 ID·기록 상한·비활성을 확인합니다. 고정 헤더 구문 검사는 기본/연산 계측/토큰 계측/두 계측의 네 빌드를 검사합니다. 실제 ASR 출력 불변성은 RP5에서 같은 진단 빌드의 끔/켬과 이전 원시 토큰을 대조합니다.
