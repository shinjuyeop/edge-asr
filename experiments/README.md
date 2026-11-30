# 이전 실험 원본

[M1 Zipformer 원본](m1_zipformer/README.md)의 프로브·참조 코드·요약·체크섬을 원래 경로에 보존합니다. 초기 원시 로그는 `archive-initial-zipformer-20261028` 태그에 있습니다.

현재 Qwen 작업은 [Python 실행 코드](../src/edge_asr/qwen/), [C++/빌드](../native/README.md), [데이터 준비 도구](../src/edge_asr/tools/data/)에서 진행합니다. 새 원시와 요약은 [results](../results/README.md)에 보관합니다. 이전 M2/M3 구현은 `src/edge_asr/legacy/`, 계획은 [보관 문서](../docs/archive/model-comparison/README.md)에 있습니다.

[Zipformer B3](zipformer_b3/README.md)는 실제 스트리밍 특징 및 상태로 고정 파티션의 CPU·Hailo 경계를 검증한다.
