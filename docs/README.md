# 문서 안내

[패키지 변경 이력](../CHANGELOG.md) · [코드와 외부 자료의 이용 조건](../THIRD_PARTY.md) · [화면과 자막 미리보기](guides/media/)

새 장비에서는 [설치와 첫 자막 확인](guides/setup.md), 연구 환경을 넘겨받을 때는 [인수인계 체크리스트](guides/deployment.md#인수인계-체크리스트)부터 확인합니다.

[개발 안내](../CONTRIBUTING.md)에서 시작하고 [현재 상태](status.md)로 작업 기준을 확인합니다.

| 목적 | 문서 |
| --- | --- |
| 시작·개발 환경 | [개발 안내](../CONTRIBUTING.md), [확인한 Host/RP5 환경](reference/environment.md), [설치](guides/setup.md) |
| 초기 연구 방향·단계 | [OPT-0~4](research/qwen3_optimization.md), [현재 연구 색인](research/README.md) |
| 문제 발견·선택의 흐름 | [ASR 최적화 과정](research/optimization_history.md) |
| 음성·자막 청취 | [Benchmark Studio와 청취](guides/listener.md) |
| 최종 연구 발표 영상 | [음원 선정·실측·영상 재현](guides/research_demo.md) |
| 실행 준비 | [Edge ASR V1.3](guides/zipformer.md#b8-운영-실행), [B4-H0 선택 실행](guides/zipformer-b4.md), [설치](guides/setup.md), [배포](guides/deployment.md) |
| 모델 설정·청취 프로필 구분 | [공유 설정 색인](../configs/README.md)에서 Zipformer B0·B1과 Qwen Q8·T·P8 구성 확인 |
| 현재 구성·실측·다음 작업 | [현재 상태](status.md) · [T·P8 음성 경계 실측](../results/summaries/optimization/boundary-20261124.md) |
| 연속 입력 평가 설계 | [Qwen 단독1배속·부분 자막·양자화 계획](research/qwen_realtime.md) |
| Zipformer 후보 검증 | [E0 데이터셋·평가 절차](guides/zipformer-e0.md), [CPU·Hailo 로드맵](research/zipformer-hailo.md) |
| 평가 기반 | [고정100개 입력](research/fixed100.md), [약1분 긴 발화](research/longform.md), [데이터](guides/datasets.md), [공통 평가](guides/evaluation.md), [manifest](../benchmarks/manifest.md) |
| 코드·경로 | [아키텍처](reference/architecture.md), [최종 정리·회귀 검증](../results/summaries/repository-cleanup-20261208.md), [이전 구조 이행](reference/structure_migration.md), [도구](reference/tooling.md), [테스트](../tests/README.md) |
| 계측 정의 | [측정 계약](reference/benchmark_design.md) |
| 실험별 상세 근거 | [optimization 기록](../results/summaries/optimization/README.md) |
| 이전 연구·실측 | [모델 비교 보관 문서](archive/model-comparison/README.md), [기존 결과](../results/summaries/README.md) |
| 이전 자막 사용 | [legacy WAV 자막](guides/legacy/live_captions.md), [Zip 1배속 평가](guides/legacy/streaming_evaluation.md) |
| 더 이전 이행 기록 | [초기 검사](archive/verification.md), [폴더 통합](archive/consolidation.md), [옛 명령](archive/command_migration.md) |

사용법은 `guides/`, 코드/계측 계약은 `reference/`, 연구 과정과 선택 근거는 `research/`, 이전 계획은 `archive/`, 측정값과 검증 결과는 `results/summaries/`에 둡니다.

현재 모델 설정과 연속 입력 명령은 [Edge ASR V1.3 배포 기준](guides/zipformer.md#b8-운영-실행), 채택 근거는 [연구 색인](research/README.md), 검증 범위는 [현재 상태](status.md)를 따릅니다. Qwen 회귀에 필요한 [공유 설정](../configs/gguf_realtime.toml)과 [대표 명령](guides/qwen3_optimization.md#현재-개발용-대표-명령)은 비교에 사용합니다.
