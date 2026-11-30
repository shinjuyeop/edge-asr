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

`weights.py`는 PyTorch를 사용한다. 특징 수집에는 sherpa-onnx 2.0.1, 그래프 검사에는 ONNX와 CPU ORT가 필요하다. DFC 3.34.0의 Python에서는 후보별 별도 작업 폴더에서 `compile.py <자산 절대경로> <이름>`을 실행한다. A1에는 `--reuse-har <B2 검증 HAR>`를 전달한다. A2와 A3의 SwooshR 및 FFN의 SwooshL은 동일 함수의 Softplus 표현을 쓴다. A3p는 projection까지, A3n은 BiasNorm까지 포함하며 둘 다 다음 cache를 반환한다.

`measure.py <자산 경로> <새 결과 폴더> <이름> cpu-b0|cpu-fp|hailo`는 처음 8회 워밍업 뒤 같은 평가 텐서 순서를 3회 반복한다. CPU는 RP5 ORT 환경, Hailo는 기존 4.23.0 Python 바인딩을 사용한다. CPU 모드는 원래 그래프와 동등 FP32 모델을 따로 읽는다. Hailo 모드는 상주 VDevice, 네트워크 그룹과 UINT8 파이프라인을 사용한다.
