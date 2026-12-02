# B12-A · 입력 공급과 native 청크 단축

## 평가 전에 고정한 선별 기준

- 공급 주기만 바꿀 때 PCM·가중치·워밍업·최종 전사·native 토큰·음향 좌표를 대조합니다. 공급 끝으로 기록한 경계 시각의 차이와 실제 endpoint 분할·cache 차이를 구분합니다. 신규 허위 전사·빈 전사·드롭·실패·적체는 검토를 중단할 결함입니다.
- 새로운 native 청크는 L1 CER가 기준보다 1.0%p 이상 악화되면 L2 재검토 뒤 확대 여부를 결정합니다. 운영 채택 단계에서는 합산 L3 CER 증가를 0.5%p 이내로 제한하고 신규 빈 전사, 정상 발화의 심각한 문두 누락 및 무음 허위 전사가 없어야 합니다. 기존 L4를 후보 조정에 사용하지 않습니다. 인식 결과가 달라지는 후보의 채택에는 별도 독립 자료를 먼저 고정합니다.
- 실제 1배속 같은 발행 조건에서 공통 단어 지연의 p95 개선이 반복되고 대응 coverage가 유지되는 후보를 장시간 대상으로 올립니다. 개선 폭 40ms와 신규 빈 전사·발화 중 갱신 및 첫 표시 회귀를 함께 검토합니다. V1.1과 보기 좋은 비교 결과는 연구 메뉴에 보존합니다.
- PCM 공급 간격은 평가기와 Listener에 있는 기존 경로에서 바꿉니다. 공급 변경 중 native Encoder, 1.5GHz 상한, 2스레드·스핀 대기 끔, 0.25와 endpoint, Kiwi·압축 로그를 고정합니다. 큐 용량은 기존 1초 시간 범위를 일치시키기 위해 청크 개수로 올림합니다.

RP5에서 새 출력 폴더를 지정하고 다른 추론과 겹치지 않게 기존 listener 잠금을 잡은 뒤 실행합니다.

```bash
B12_OUT="$new_results" bash experiments/zipformer_b12a/run.sh paced paired 100 baseline
B12_OUT="$new_results" bash experiments/zipformer_b12a/run.sh paced paired 40 experiment
```

## 모델 규격과 재수출

고정 체크포인트를 CPU PyTorch에서 strict로 읽습니다. 모델 정보는 널리 공개된 설정과 실제 체크포인트·배포 ONNX 텐서의 모양을 대조한 값입니다. [174M 명세](model-174m.json) · [게시자 릴리스](https://huggingface.co/kangkyu/icefall-asr-ko-streaming-zipformer-174m/tree/f0e73b1653c3ea75898c6d949dd71c690c9121da)

위치가 다른 작업 폴더의 icefall을 사용합니다. PyTorch 2.13.0+cu130에 연결한 k2와 ONNX Runtime 1.32.0의 양자화 도구는 개발 PC 전용입니다. 보드에서는 기존 sherpa-onnx 2.0.1의 내장 ORT 1.28.2로 실행합니다. 설치한 wheel과 버전은 Host 원시 기록에 저장합니다. [고정 icefall exporter](https://github.com/k2-fsa/icefall/blob/380850824ac01049cedcc6cd667fdbc6fd372496/egs/librispeech/ASR/zipformer/export-onnx-streaming.py) · [k2 wheel](https://k2-fsa.github.io/k2/installation/from_wheels.html)

```bash
PYTHONPATH="src:$export_deps" CUDA_VISIBLE_DEVICES='' "$torch_python" -B \
  -m experiments.zipformer_b12a.export "$icefall" experiments/zipformer_b12a/model-174m.json \
  "$checkpoint" "$tokens" "$b10c_rp5/features/natural.f32" "$export320" --chunk 16
```

320ms의 재수출·상태·출력 검사를 먼저 완료합니다. 같은 절차의 `--chunk 8`은 160ms를 생성합니다. 대조 도구는 실제 Fbank 창에서 PyTorch trace와 FP32 ONNX의 자체 cache를 매 호출 전달하고 feature hop, processed length, 출력 프레임을 확인합니다. 배포 FP32 입력·출력과 맞닿는 ONNX INT8은 Encoder·Joiner의 MatMul, Predictor의 MatMul·Gather만 원래 방식으로 양자화합니다.

```bash
PYTHONPATH=src "$onnx_python" -B -m experiments.zipformer_b12a.models \
  "$deployed320" "$export320" "$export160"
```

체크포인트 left context 128은 50Hz의 128프레임입니다. 각 stack의 장치 상태는 자기 다운샘플링 비율에 맞춰 과거 2.56초를 유지합니다. 174M 스택 비율 8에 대해 4프레임 청크는 나누어떨어지지 않으므로 80ms의 export를 거부합니다.

RP5의 native 실험 구성은 `models/zipformer-b12a-20261202-01/export-320/`과 `export-160/`을 참조합니다. 기존 배포 자산 옆에 별도 배치합니다. 160ms 설정은 `export-160/deployed-decoder.int8.onnx`, `export-160/deployed-joiner.int8.onnx`에 기존 배포 파일을 각각 byte 단위 그대로 복사해 사용합니다. 생성한 후보의 Predictor와 Joiner도 검증 자산으로 보존합니다. 연구 디렉터리에서 `find export-{320,160} -type f -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS`로 목록을 만듭니다. RP5에서 `sha256sum -c SHA256SUMS`로 대조합니다. `eval-native.sh`는 대조와 추론 잠금을 자동 적용합니다.

```bash
B12_OUT="$new_results" B12_CONFIG=configs/zipformer/b12a-native-160-int8.toml \
  bash experiments/zipformer_b12a/run.sh fast smoke 100 n160
B12_OUT="$new_results" B12_TRACE=ort bash experiments/zipformer_b12a/run.sh \
  profile long1 20 roles 5
```

고속 프로파일에서 feed는 PCM view와 Fbank 공급, role은 별도 ORT API 계측입니다. 실제 자막 지연은 동일 PCM의 1배속 기록으로 검산합니다.

같은 30분 지속·재개 PCM에 대한 V1.1 100ms와 80ms 공급 대조는 `B12_OUT="$new_results" bash experiments/zipformer_b12a/eval-sustained.sh`로 실행합니다. 실제 운영과 같은 압축 자막 기록을 사용하고 진단용 전체 토큰열 trace는 끕니다. worker의 PSS와 코어별 시스템 CPU tick을 외부에서 10초마다 표본화합니다. 코어 tick은 전체 시스템 사용량이며 추론 프로세스에만 귀속되는 수치는 별도로 기록합니다.
