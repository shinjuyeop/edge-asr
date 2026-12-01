# B9 Hybrid ASR 대조

원본 Hybrid 체크아웃은 저장소 밖에 둔다. upstream `e4f9eaa3c4573c52b87ddccea61baf4f1bec6985`의 코드와 공개 v0.1.0 릴리스 모델을 사용한다. 기본 YAML의 10ms 공급, Greedy LIVE, 3초 REFINE, 양 끝 0.5초, accumulate 설정을 유지한다. LIVE 모드는 REFINE 워커만 생략한다. [upstream 저장소](https://github.com/minjaehong-boop/hybrid_asr) · [모델 릴리스](https://github.com/minjaehong-boop/hybrid_asr/releases/tag/v0.1.0)

Hybrid의 원본 WAV 스케줄러·워커·자막 합성 및 quickspacer를 호출한다. 비교용 드라이버는 공통 PCM 공급 전 동일 첫 2.5초를 워밍업하고 측정 전에 스트림 상태를 비운다. 각 시스템의 실제 모델 처리 주기는 별개다. Hybrid 최종 연결 CER는 배출 뒤 마지막 실제 표시 문자열을 대상으로 계산한다. LIVE 원전사와 표시 결과를 별도로 보존한다.

RP5에서 `~/projects/hybrid-asr-b9-reference`에 분리한 upstream과 자체 `.venv`를 준비한다. 개발 자료만 사용하며 기본 CPU 상한은 1.5GHz다.

```bash
for mode in edge live full; do
  bash experiments/hybrid_b9/run.sh "$mode" smoke paced
  bash experiments/hybrid_b9/run.sh "$mode" pilot paced
done
```

원시 결과와 장비 복원은 기존 thermal-run과 클럭 가드를 사용한다. `--fast` 결과는 전체 고속 처리의 범위로 저장한다.
