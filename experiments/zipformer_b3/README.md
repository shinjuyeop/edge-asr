# Zipformer B3 고정 파티션 실험

Host에서는 B0 특징·상태 수집, 체크포인트 추출, CPU 대조와 HEF 컴파일을 수행한다. RP5에서는 같은 평가 텐서로 각 경계를 반복 실행한다. 모델·HEF와 원시 기록은 별도 실행 경로에 보관한다.

```bash
asset=models/zipformer-b3-20261130-01
b2=results/optimization/zipformer-b2-20261130-01/host
exp=experiments/zipformer_b3
mkdir -p "$asset"
python "$exp/weights.py" models/zipformer-b2-20261130-01/epoch-99.pt "$asset/checkpoint-parts.npz"
PYTHONPATH=src python "$exp/capture.py" "$asset"
cp "$b2/zipformer-fp32-first-conv-verified.onnx" "$asset/a1.onnx"
cp "$b2/zipformer-fp32-conv-stem.onnx" "$asset/a2-b0.onnx"
python "$exp/graphs.py" "$asset"
python "$exp/subsampling.py" "$asset"
```

`weights.py`는 PyTorch를 사용한다. 특징 수집에는 sherpa-onnx 2.0.1, 그래프 검사에는 ONNX와 CPU ORT가 필요하다. DFC 3.34.0의 Python에서는 후보별 별도 작업 폴더에서 `compile.py <자산 절대경로> <이름>`을 실행한다. A1에는 `--reuse-har <B2 검증 HAR>`를 전달한다. A2·A3 stem의 SwooshR 및 ConvNeXt·FFN의 SwooshL은 동일 함수의 Softplus 표현을 쓴다. A3p는 projection까지, A3n은 BiasNorm까지 포함하며 둘 다 다음 cache를 반환한다.

`measure.py <자산 경로> <새 결과 폴더> <이름> cpu-b0|cpu-fp|hailo`는 처음 8회 워밍업 뒤 같은 평가 텐서 순서를 3회 반복한다. CPU는 RP5 ORT 환경, Hailo는 기존 4.23.0 Python 바인딩을 사용한다. CPU 모드는 원래 그래프와 동등 FP32 모델을 따로 읽는다. Hailo 모드는 상주 VDevice, 네트워크 그룹과 UINT8 파이프라인을 사용한다.

## 동등성 검사와 선택 실행

`verify.py <자산 경로>`는 보정 자료와 WAV 해시가 다른 98개 표본에서 원본 체크포인트, 전체 B0의 중간 출력, 고정 FP32 파티션을 대조한다. DFC의 기본 통계 수집 개수는 64다. 위 컴파일 도구는 전체 183개를 명시하며 컴파일 로그의 `Using dataset with 183 entries`로 확인한다.

Host에서 선택 경계를 지정하면 B0와 같은 나머지 노드·메타데이터를 가진 Encoder와 TOML을 생성한다. A3n의 mask가 읽는 모양도 batch 1의 고정 상수로 치환한다. RP5에서 기존 sherpa-onnx에 연결할 때는 검증한 ORT 1.28.2 라이브러리와 같은 API 28 헤더를 사용한다. C++ 연산자가 파이프라인을 한 번 열고 실제 각 특징·cache에 대해 HailoRT를 동기 호출한다. HailoRT가 FP32 사용자 버퍼를 장치 정수 포맷으로 변환한다. [ORT의 custom operator 등록 방식](https://onnxruntime.ai/docs/reference/operators/add-custom-op.html)

```bash
# Host
python experiments/zipformer_b3/connect.py "$asset" a3p
python experiments/zipformer_b3/connect.py "$asset" a3n --suffix=-v2
python experiments/zipformer_b3/connect.py "$asset" a3n bc --suffix=-v2

# RP5, 저장된 B3 실행 자산과 E0 자료 사용
asset=models/zipformer-b3-20261130-01
test -s "$asset/libb3-full.so" || bash experiments/zipformer_b3/build.sh "$asset/libb3-full.so"
env LD_PRELOAD="$PWD/$asset/libb3-full.so" \
  EDGE_ASR_ORT_LIBRARY="$PWD/.venv/lib/python3.11/site-packages/sherpa_onnx/lib/libonnxruntime.so" \
  EDGE_ASR_B3_ASSETS="$PWD/$asset/fullcal" \
  .venv/bin/python scripts/edge_asr.py tools replay-asr --config "$asset/a3n-v2.toml" \
  --manifest data/evaluation/zipformer-e0-20261130-01/smoke.jsonl --gap-s 2 \
  --warmup-max-s 2.5 --fast --trace-native --output /tmp/zipformer-b3-smoke-new
```

`EDGE_ASR_B3_ASSETS`에는 선택한 HEF가 있어야 한다. 같은 실행의 6개 최종 HEF는 `fullcal/`에 보관했다. A3n 분할 CPU 대조에는 `a3n-v2.toml`, `EDGE_ASR_B3_SPLIT_CPU=1`과 같은 폴더의 `a3-b0.onnx`를 사용한다. 복수 HEF 대조에는 `a3n-bc-v2.toml`과 `EDGE_ASR_B3_MULTIPLE=1`을 사용해 한 VDevice를 공유한다. 운영 CPU 경로는 별도 환경변수 없이 [B0 프로필](../../configs/zipformer/b0.toml)을 사용한다. 시간 비교에는 기존 열 보호 실행기와 1.5GHz 상한을 적용한다.
