# B9 Hybrid ASR 대조

원본 Hybrid 체크아웃은 저장소 밖에 둔다. upstream `e4f9eaa3c4573c52b87ddccea61baf4f1bec6985`의 코드와 공개 v0.1.0 릴리스 모델을 사용한다. 기본 YAML의 10ms 공급, Greedy LIVE, 3초 REFINE, 양 끝 0.5초, accumulate 설정을 유지한다. LIVE 모드는 REFINE 워커만 생략한다. [upstream 저장소](https://github.com/minjaehong-boop/hybrid_asr) · [모델 릴리스](https://github.com/minjaehong-boop/hybrid_asr/releases/tag/v0.1.0)

Hybrid의 원본 WAV 스케줄러·워커·자막 합성 및 quickspacer를 호출한다. 비교용 드라이버는 공통 PCM 공급 전 동일 첫 2.5초를 각 모델에 두 번 입력하고 측정 전에 스트림 상태를 비운다. 각 시스템의 실제 모델 처리 주기는 별개다. Hybrid 최종 연결 CER는 배출 뒤 마지막 실제 표시 문자열을 대상으로 계산한다. LIVE 원전사와 표시 결과를 별도로 보존한다.

RP5에서 `~/projects/hybrid-asr-b9-reference`에 분리한 upstream과 자체 `.venv`를 준비한다. 개발 자료만 사용하며 기본 CPU 상한은 1.5GHz다.

```bash
export B9_OUT="results/optimization/hybrid-b9-$(date +%Y%m%d-%H%M%S)-reproduction"
for mode in edge live full; do
  bash experiments/hybrid_b9/run.sh "$mode" smoke paced
  bash experiments/hybrid_b9/run.sh "$mode" pilot paced
done
```

원시 결과와 장비 복원은 기존 thermal-run과 클럭 가드를 사용한다. `--fast` 결과는 전체 고속 처리의 범위로 저장한다.

## 재현 자산과 범위

RP5에서 외부 저장소를 위 커밋으로 고정합니다. 릴리스의 두 ZIP을 SHA-256으로 검증한 후 원본 디렉터리 `models/streaming_model/`과 `models/refine_model/`에 각각 풉니다.

| 파일 | SHA-256 |
| --- | --- |
| `streaming_model.zip` | `b34d2e22da68bc4665e63f81bb08455dbf43d21f5317d5b93f647eb8d96a85f9` |
| `refine_model.zip` | `363f2f63da3ef94651f3c79368dd5e7ee4b05ef35e85f183bdff3c9048c3cef8` |

독립 venv의 RP5 Python은 3.13.5다. 사용 패키지는 sherpa-onnx/core 2.0.1, NumPy 2.4.6, librosa 1.0.1, SoundFile 0.14.0, PyYAML 6.0.4, quickspacer 1.0.4, TensorFlow 2.22, Keras 3.15.1이다. 원본 코드는 저장소 외부에 유지한다. 체크아웃 루트에는 별도 LICENSE 파일이 없으며 REFINE 모델 경로의 안내는 FunASR를 참조한다. 배포와 재사용 라이선스는 해당 원본 릴리스 및 모델 조건을 확인한다. [upstream 코드](https://github.com/minjaehong-boop/hybrid_asr/tree/e4f9eaa3c4573c52b87ddccea61baf4f1bec6985) · [SenseVoice](https://github.com/FunAudioLLM/SenseVoice)

`paired`는 B7 저음량·자연발화 대조, `onset`은 B5-1의 문두 재현 PCM이다. `fixed100`, `seoul8`, `reading4`, `cv24`, `long5`는 E0 개발·지속 자료다. 기존 입력과 같은 순서와 정답을 사용한다. 본 실험은 별도 온도 입장 대기를 생략한 운영 부하로 실행하고 실제 클럭과 현재 제한을 기록한다. 원본 모델의 발행 로직과 원래 공급 단위를 유지하며 워밍업 위치·계측·공식 CER 계산은 공통 입력에 맞춘다.

원시 회수 뒤 Host에서 다음으로 보고서의 JSON을 다시 계산한다. `B9_OUT`으로 새 실행 폴더를 지정한다. `B9_TRACE_NATIVE=0`은 선택 Edge 추적 없이 비교하는 설정이다.

```bash
PYTHONPATH=src:. .venv/bin/python -B -m experiments.hybrid_b9.summarize \
  results/optimization/hybrid-b9-20261201-02/rp5 \
  results/summaries/hybrid-b9-20261201.json \
  --refactor results/optimization/hybrid-b9-20261201-02-refactor/rp5
```
