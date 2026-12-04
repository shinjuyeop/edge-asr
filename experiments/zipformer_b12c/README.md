# B12-C · 320ms Encoder 양자화

Edge ASR V1.1의 배포 Encoder와 B12-A의 320ms FP32 재수출본을 대응한다. 선택한 FFN
투영 외에는 배포 그래프를 그대로 사용한다. Predictor·Joiner·토큰과 실행 정책은
`configs/zipformer/cpu-efficient-blank025.toml`을 기준으로 한다. 평가마다 같은 프로필에서
Encoder 경로만 변경한다.

## 확대 및 채택 기준

- L0·L1·L2에서 오류를 먼저 확인한다. 빈 전사 신규 발생, 기존 정상 무음의 허위 전사,
  모델 오류, 확정 유실, 청크 계약 위반은 탈락이다. 정상 endpoint·EOF 처리를 확인한다.
- 새로 연속 3자 이상 문두를 삭제한 발화가 한 개라도 있으면 확대하지 않는다. 파일럿과
  저음량의 CER 악화를 각각 0.5%p 이내로 허용하고 치환·삽입·삭제를 따로 검토한다.
- 동등한 비교에서 고속과 1배속 Decode p95가 둘 다 5% 이상 줄면 가속 후보,
  실제 PSS와 모델 자산이 각각 5%, 20% 이상 줄면 경량 후보로 검토한다.
  경량 후보의 Decode p95 악화는 2% 이내로 제한한다.
- 확대하면 같은 자료의 L3, 새 독립 평가, 1배속 및 30분을 검증한다. 단어 표시 p95
  악화 50ms, 발화 중 갱신 공백 p95 악화 100ms를 상한으로 하고 단어 coverage 하락,
  중대한 문두 누락, 열 제한·입력 드롭·실패·확정 유실을 확인한다.
- 배포 모델과 재수출 대조를 분리한다. B8 L4는 보존하고 이번 보정 및 후보 선택에서는
  열지 않는다. 보정과 E0 평가의 음원 식별 정보를 분리한다.

## 재현

Host의 새 Python 환경에 ONNX 1.23.2, ORT 1.32.0, kaldi-native-fbank를 설치한다.
`stock`은 기존 배포 Encoder, `fp32`는 B12-A의 `export-320/encoder.onnx`,
`host`는 새 결과 디렉터리다. 학습 체크포인트와 재수출 해시는 B12-A에서 확인한다.

```sh
export PYTHONPATH=src
"$python" -m experiments.zipformer_b12c.calibrate "$stock" "$host/ranges.json"
"$python" -m experiments.zipformer_b12c.graphs "$stock" "$fp32" "$host/subset-w4a8.onnx" \
  --scope subset --format int4 --block 64
"$python" -m experiments.zipformer_b12c.graphs "$stock" "$fp32" "$host/stack4-qdq.onnx" \
  --scope stack4 --format qdq --per-channel --ranges "$host/ranges.json"
"$python" -m experiments.zipformer_b12c.probes "$stock" "$fp32" \
  "$b10c_graphs" "$b10c_taps" "$b11_graphs" "$b11_taps" "$host/probes"
aarch64-linux-gnu-g++ -std=c++17 -O3 -mcpu=cortex-a76 -Wall -Wextra -Werror \
  -I"$ort_headers" experiments/zipformer_b12c/bench.cc -ldl -o "$host/bench"
```

보드에서 `bench`와 `probes/`의 SHA-256 목록을 읽는다. 전체 ASR 후보용 별도
디렉터리에는 ONNX와 변환 JSON을 둔다. 각 목록은 자기 파일을 포함하지 않는다.
RP5 실행은 별도 결과 경로를 사용하고 1.5GHz·2스레드에서 기존 클럭 가드와 잠금을
재사용한다. 모델 경계의 ABI와 엔진 초기화는 보드에서 확인한다.

```sh
B12_OUT="$micro_run" bash experiments/zipformer_b12c/run.sh micro "$probes"
B12_OUT="$pilot_run" bash experiments/zipformer_b12c/run.sh fast "$models" \
  pilot stock subset-w4a8 stack4-qdq
B12_OUT="$paced_run" bash experiments/zipformer_b12c/run.sh paced "$models" \
  paired stock stack4-w4a8
```

Matrix와 FFN의 초기화는 graph 최적화 및 packing을 포함하는 합계로 기록한다.
`prepared_memory`와 `steady_memory`는 해당 프로세스에서 FP32 대조를 만들기 전이다.
타이밍은 같은 가중치 반복과 실제 가중치 순환으로 나눈다. 예측 결과의 MAE·RMSE는
같은 입력의 FP32와 비교하며 profiler가 켜진 실행은 별도다.

회수한 실행을 `archive/` 아래 실행 묶음별로 배치하고, 변환 영수증과 보정 기록이
있는 `host` 경로를 전달해 비교표용 JSON을 다시 만든다. `ort-nodes/`에 둔
추적은 Encoder 연산자 종류·호출 수를 함께 집계한다.

```sh
PYTHONPATH=src .venv/bin/python -B -m experiments.zipformer_b12c.report \
  "$archive" "$summary" --host "$host"
```
