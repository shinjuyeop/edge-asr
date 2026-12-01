# B6-B · RP5 CPU 추론 최적화

같은 Zipformer 174M INT8 320ms 모델, 100ms PCM, 1.2초 trailing blank와 Encoder cache를 사용한다. Greedy 0과 0.25는 별도로 대조한다. 원음 순서·SHA-256·입력 간격과 워밍업을 맞춘다. L4와 30분 최종 검증은 B8에 둔다. [E0 절차](../../docs/guides/zipformer-e0.md) · [B2 프로파일](../../results/summaries/zipformer-b2-20261130.md)

## 실행

RP5에서 기존 `.venv`와 모델을 사용한다. 가드는 해당 시험 중에만 CPU 상한을 설정하고 종료 때 기존 값과 governor를 복원한다. 측정 중 기존 열 보호를 유지한다. 고속 실행의 온도와 표시 시각은 1배속 운영 지표와 분리한다.

```bash
export B6_OUT=results/optimization/zipformer-b6b-reproduce-01
bash experiments/zipformer_b6b/run.sh replay 0 2 default smoke original fast
bash experiments/zipformer_b6b/run.sh replay 0 2 sleep smoke reduced-spin fast
bash experiments/zipformer_b6b/run.sh profile 0 2 default long1 stages 5 ort
B5_CPU_MAX_KHZ=2400000 bash experiments/zipformer_b6b/run.sh replay 0.25 2 sleep seoul8 deployment paced
```

인자는 모드, blank penalty, 모델 스레드, ORT 옵션, 입력 자료, 실행 식별자 순이다. 마지막 인자는 replay의 `fast`·`paced`, 또는 profile의 길이(초)와 계측 범위(`plain`·`ort`·`nodes`·`pmu`·`sample`)다. 같은 ID로 결과를 덮어쓰지 않는다. `B5_CPU_LIST`는 선택형 OS affinity, `B5_MANIFEST`는 `custom`의 별도 입력을 지정한다. ORT 호출 추적은 B2의 별도 바이너리를 사용하고, PMU 모드는 결과 폴더 아래 별도로 풀어 놓은 ARM64 Linux perf를 사용한다.

`cpu_provider_config`는 저장소 루트 기준의 ORT CPU 옵션 파일이다. Zipformer 어댑터가 해당 파일의 경로를 sherpa-onnx의 `cpu:<파일>`에 전달하고 실행 기록은 SHA-256을 보존한다. 기존 B0는 기본 ORT 설정을 사용한다. `sleep`은 `SessionConfig.session.intra_op.allow_spinning=0`, `spin100`과 `spin1000`은 각각 100μs·1ms의 intra-op spin 상한이다. 메모리 arena·pattern, prepacking·KleidiAI와 graph 최적화는 개별 대조로 둔다. [sherpa-onnx v2.0.1 세션 설정](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.1/sherpa-onnx/csrc/session.cc) · [ORT 스레드 설정](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)

## 비교

`report.py`는 원시 실행 경로와 비교 목록을 받아 PCM·순서·워밍업·가중치 해시를 확인한다. 보존 E0 도구로 표기 전후 토큰·본문 확정·빈 종료·음성 좌표를 대조하고, 1배속에서만 표시 지연을 집계한다. `annotations`에 해당 자료의 TextGrid manifest 경로를 넣으면 단어 끝→표시와 발화 중 갱신 공백을 계산한다.

```json
{
  "annotations": {},
  "pairs": {
    "smoke": {
      "runs": [
        "smoke-b0-off-fast-1500000-p0-t2-default-original",
        "smoke-b0-off-fast-1500000-p0-t2-sleep-reduced-spin"
      ]
    }
  }
}
```

`clock_change`와 `penalty_change`는 그 차이가 비교의 독립 변수일 때 표시한다.

```bash
PYTHONPATH=src .venv/bin/python -B -m experiments.zipformer_b6b.report \
  "$B6_OUT/rp5" "$B6_OUT/pair-plan.json" \
  --low-volume data/evaluation/zipformer-e0-20261130-01/low-volume.jsonl
```
