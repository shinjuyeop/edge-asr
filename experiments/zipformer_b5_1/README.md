# B5-1 저음량·첫 토큰 시험

B0 320ms INT8을 기준으로 같은 100ms WAV 청크·2초 파일 간격·별도 2.5초 워밍업을 사용한다. `fixed12`는 RMS −88~−42dBFS인 20ms 창에 최대 12dB를 더한다. `rms24`는 같은 범위에 −42dBFS를 목표로 최대 24dB를 더한다. 둘 다 증폭 중 피크를 0.98로 제한하고 5ms 램프를 사용한다. RMS가 하한보다 낮은 창은 증폭하지 않는다. gain 계산은 도착한 100ms 블록의 현재 20ms 창까지만 사용하며 실제 음성/VAD 판단을 하지 않는다.

```bash
bash experiments/zipformer_b5_1/run.sh screen
bash experiments/zipformer_b5_1/run.sh compare onset h0 rms24 fast
bash experiments/zipformer_b5_1/run.sh compare smoke b0 rms24 paced
```

첫 명령은 CPU 후보 선별이다. 둘째와 셋째는 선택 조합의 예시다. `B5_OUT`으로 별도 실험 경로를 지정할 수 있다. 이미 존재하는 실행은 평가기가 거절한다. 클럭 변경에 필요한 RP5 권한과 기존 Hailo 자산을 사용하며, 종료 시 이전 클럭 상한과 governor를 복원한다. 출력은 기존 E0 평가 형식이며 gain 후보는 `worker.json`의 `input_gain`에 모델에 공급한 float32 PCM 해시와 설정·처리 비용을 보존한다. onset과 solo의 별도 gain 로그에서 창별 RMS와 계수를 확인할 수 있다. 워밍업과 EOF 모델용 영점 패딩은 이득 집계에서 제외한다.
