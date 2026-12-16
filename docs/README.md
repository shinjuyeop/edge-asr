# Edge ASR 문서 안내

처음 사용하는 장비에서는 [설치와 첫 자막 확인](guides/setup.md)으로 시작합니다. 기존 연구 자료를 넘겨받을 때는 [인수인계 체크리스트](guides/deployment.md#인수인계-체크리스트)를 따릅니다. 운영 기준은 [Edge ASR V1.3](status.md)입니다.

## 설치와 운영

| 할 일 | 안내 |
| --- | --- |
| 설치 진단과 원격 접속 | [서버 시작 전 검사](guides/setup.md#서버를-열지-않고-진단하기) · [SSH 터널](guides/setup.md#다른-pc에서-접속) · [문제 해결](guides/setup.md#문제-해결) |
| 실시간 자막·녹음·저장 결과 재생 | [Benchmark Studio](guides/listener.md) · [RP5 USB 마이크](guides/listener.md#rp5-usb-마이크) · [브라우저 마이크](guides/listener.md#집-pc-브라우저-마이크) |
| 실행 설정과 복구 | [운영 실행](guides/zipformer.md#b8-운영-실행) · [모델과 프로필](../configs/README.md) · [배포와 복구](guides/deployment.md) |
| 공개 범위 확인 | [변경 이력](../CHANGELOG.md) · [자체 코드와 외부 자료 이용 조건](../THIRD_PARTY.md) |

## 개발과 검증

| 할 일 | 안내 |
| --- | --- |
| 코드 수정과 테스트 | [개발 절차](../CONTRIBUTING.md) · [아키텍처](reference/architecture.md) · [명령](reference/tooling.md) · [테스트](../tests/README.md) · [기존 장비](reference/environment.md) |
| 데이터 준비와 채점 | [자료별 출처](guides/datasets.md) · [입력 형식](../benchmarks/manifest.md) · [평가와 재채점](guides/evaluation.md) · [측정 계약](reference/benchmark_design.md) |
| 실측 범위 확인 | [검증 상태](status.md) · [전체 실측 색인](../results/summaries/README.md) · [Qwen 기록](../results/summaries/optimization/README.md) |
| 기술 회귀 | [Zipformer B0](guides/zipformer.md#대표-실행) · [Qwen GGUF](guides/qwen3_optimization.md#현재-개발용-대표-명령) |

## 연구와 보존 자료

- [연구 색인](research/README.md) · [선택 과정](research/optimization_history.md) · [발표 영상 재현](guides/research_demo.md) · [화면 미리보기](guides/media/)
- [Zipformer E0](guides/zipformer-e0.md) · [CPU·Hailo 로드맵](research/zipformer-hailo.md) · [B4-H0 실행](guides/zipformer-b4.md)
- [Qwen OPT-0~4](research/qwen3_optimization.md) · [연속 입력](research/qwen_realtime.md) · [고정 100개](research/fixed100.md) · [긴 발화](research/longform.md) · [T·P8 경계 실측](../results/summaries/optimization/boundary-20261124.md)
- [과거 모델 비교](archive/model-comparison/README.md) · [이전 WAV 자막](guides/legacy/live_captions.md) · [이전 Zip 평가](guides/legacy/streaming_evaluation.md)
- [구조 이행](reference/structure_migration.md) · [12월 8일 정리 기록](../results/summaries/repository-cleanup-20261208.md) · [초기 검사](archive/verification.md) · [폴더 통합](archive/consolidation.md) · [옛 명령](archive/command_migration.md)
