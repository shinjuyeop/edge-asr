# B10-A ONNX Encoder와 B7-2 실시간 띄어쓰기 재현

B9 복구 태그 `zipformer-v1-b9`의 Zipformer 174M 320ms INT8, Greedy 0.25, 2스레드, ORT 스핀 대기 비활성화, 1.5GHz를 기준으로 사용합니다. 그래프 비교는 Encoder만 바꾸고, 띄어쓰기 비교는 같은 Encoder와 PCM으로 실행합니다. 두 후보 모두 별도 실행 폴더에 기록합니다. [E0 절차](../../docs/guides/zipformer-e0.md)

## 그래프 후보와 독립 검증

Host에서 ONNX 및 ORT가 있는 기존 실험 환경을 사용합니다. `--refresh-shapes`는 downsample padding 이전 길이를 담은 중간 메타데이터를 비워 ORT에 shape 재추론을 맡깁니다. 입력·출력의 심볼 `N`만 1로 고정합니다. cache 값, processed lengths, 임베딩, 마스크, 파라미터와 양자화 연산은 보존합니다.

```bash
base=models/asr-comparison-20261127-01/zipformer-174m-320ms/encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx
out=results/optimization/zipformer-b10a-example
py=results/optimization/zipformer-b2-20261130-01/host/onnx-env/bin/python
mkdir -p "$out/host/optimized"
PYTHONPATH=src "$py" -B -m experiments.zipformer_b10a.specialize_encoder \
  "$base" "$out/host/encoder-batch1.int8.onnx" --refresh-shapes
PYTHONPATH=src "$py" -B -m experiments.zipformer_b10a.encoder_audit \
  "$base" "$out/host/encoder-batch1.int8.onnx" --graph-dir "$out/host/optimized"
```

RP5의 ORT 1.28.2 실행 그래프는 공식 API 28 헤더와 `dump_ort_graph.cc`로 추출합니다. 후보·기준의 최적화 그래프에서 연산 종류를 세고, `steps.jsonl`의 호출 경계 시간 및 B2의 병렬 노드 trace 합계를 분리합니다. 저장된 최적화 그래프는 그 장비의 진단 자산으로 보관합니다.

검증된 후보 Encoder를 별도 자산 경로로 전달한 뒤 해시를 비교합니다. V1 TOML 복사본에서 `model.encoder`만 그 자산으로 연결합니다. 다음 명령은 현장 실행 시 평가가 없는 상태에서 같은 1.5GHz 가드를 사용합니다. `B10_CONFIG`는 해당 복사본입니다.

```bash
export B10_OUT=results/optimization/zipformer-b10a-example
bash experiments/zipformer_b10a/run.sh fast smoke v1
B10_CONFIG="$B10_OUT/batch1.toml" bash experiments/zipformer_b10a/run.sh fast smoke batch1
bash experiments/zipformer_b10a/run.sh profile long1 v1-5s-a 5
B10_TRACE=ort bash experiments/zipformer_b10a/run.sh profile long1 v1-5s-trace 5
```

## 표시 정책 선별과 RP5 실제 평가

Host의 `spacing_audit`는 저장 이벤트를 읽습니다. 같은 본문 접두부의 표기 점수와 일치한 문자 사이만 채점한 정렬 점수는 분리합니다. 0.5·1.0·1.5초 및 가변 간격을 같은 기록에 대조합니다.

```bash
PYTHONPATH=src .venv/bin/python -B -m experiments.zipformer_b10a.spacing_audit \
  --runtime runtimes/zipformer-caption-kiwi-0.25/host \
  results/optimization/hybrid-b9-20261201-02/rp5/pilot-edge-paced
```

RP5에서 선택한 정책은 원시 이벤트와 다른 파일 `captions.jsonl`에 실제 표시 발행 시각을 기록합니다. 기준과 후보를 같은 입력으로 실행하고 끝까지 배출합니다.

```bash
bash experiments/zipformer_b10a/run.sh paced paired final
B10_DISPLAY=0.5 bash experiments/zipformer_b10a/run.sh paced paired live-spacing
```

회수 경로를 `report`에 넘깁니다. 1배속 저장 기록에서만 표시 지연을 집계합니다. 장문 대조에 B9 기록을 사용하면 소스 커밋 차이도 JSON에서 확인할 수 있습니다.

```bash
PYTHONPATH=src .venv/bin/python -B -m experiments.zipformer_b10a.report \
  "$B10_OUT/rp5" --b9 results/optimization/hybrid-b9-20261201-02/rp5
```
