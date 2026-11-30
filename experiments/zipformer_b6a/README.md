# Zipformer B6-A 실험 도구

Raspberry Pi 5 + Hailo-8L(PCIe Gen2 ×1, HailoRT 4.23.0, DFC 3.34.0) 환경에서 한국어 Zipformer 174M INT8 Encoder의 A3n 문두 누락 분석(Stage 1)과 더 큰 연속 Encoder 파티션의 FP32 재구성·컴파일·실측·통합 평가(Stage 2~7)에 사용한 스크립트와 C++ custom operator입니다.

## 주요 파일

- `extract_weights.py`: 원본 FP32 체크포인트(`epoch-99.pt`)의 SHA-256을 검증하고 Encoder 977개 FP32 텐서를 추출합니다.
- `reconstruct.py`: 임의 연속 Zipformer2 Encoder 층/스택(Stack 1~6)을 동적 `Range`/`GatherElements`/`Tile` 없이 고정 batch 1 + 동적 additive attention mask FP32 ONNX로 재구성합니다.
- `reconstruct_h4.py`, `reconstruct_subblocks.py`: Subsampling+Encoder 연속 파티션(`h4_a3n_s1`, `h4_a3n_ffn1`) 및 Single-Context 연속 Encoder 서브블록(`s3_l0_tail2`, `s4_l0_tail2`)을 FP32 ONNX로 구성합니다.
- `extract_b0_subgraphs.py`: 운영 B0 INT8 ONNX에서 동일 경계의 CPU 대조 서브그래프를 추출합니다.
- `collect_calib.py`: E0 개발 자료에서 WAV SHA-256이 분리된 캘리브레이션(173스텝), 평가(98스텝), 연속 폐루프(196스텝) 텐서를 수집합니다.
- `compile_encoder.py`, `compile_h4.py`, `compile_subblocks.py`: Hailo DFC 3.34.0 파싱·양자화·HEF 컴파일 스크립트입니다.
- `export_ports.py`: `quantized.har`에서 HEF VStream 이름과 논리 ONNX 입출력 이름 매핑(`.ports.json`, `.ports.txt`)을 추출합니다.
- `hybrid_b6a.cc`, `build_b6a.sh`: `sherpa-onnx` 내장 ONNX Runtime 1.28.2용 `edge_asr.b6a` C++17 custom operator입니다. 동적 `bool [1,128]` 마스크 변환과 zero-copy NHWC 전송을 지원합니다.
- `connect_b6a.py`: 운영 B0 Encoder 그래프에서 선택 경계만 `edge_asr.b6a` 노드로 치환하고 대체된 CPU 노드 누수(0건)를 검증합니다.
- `measure_b6a.py`, `eval_rp5_b6a.py`, `bench_subblocks_rp5.py`: RP5 1.5GHz 단독 왕복 지연, CPU 시간, 98표본 양자화 오차, 196스텝 폐루프 캐시 재사용 오차, 복수 HEF `ROUND_ROBIN` 전환 비용을 실측합니다.
- `run_rp5_e2e.sh`, `analyze_b6a.py`: RP5 1.5GHz `thermal-run` 기반 통합 `sherpa-onnx` 평가 실행 및 공식 `ko_cer_v1` 집계 스크립트입니다.

## 결과 요약

전체 분석과 RP5 실측 비교표, 기술적 한계 및 후속 계획은 [Zipformer B6-A 결과 요약](../../results/summaries/zipformer-b6a-20261130.md)을 참고하세요.
