# B5-2 탐색 및 정확도 대조

이 단계의 실험은 B0 INT8, 100ms PCM 공급, 320ms 모델 청크, 2스레드, 1.2초 trailing blank와 기존 cache 동작을 고정한다. CPU 상한은 1.5GHz다. 기존 회수 기록의 입력 해시·프레임·정답·실행 범위와 설정을 검증한 경우 재사용한다. 기존 B5-1 가드와 E0 평가기를 사용한다. Hailo 모델과 HEF는 기존 자산을 참조한다.

## 선별 기준

- 개발군에서 가설의 치환·삽입·누락과 원음별 문두 연속 삭제를 각각 비교한다. 평균 개선 외에 신규 완전 빈 전사, 의미를 바꾸는 문두 삭제, 음성이 없는 구간의 신규 허위 확정을 별도로 본다.
- B4의 L3 합산 +0.5%p, 세트별 +1.5%p 상한과 실제 1배속 공통 단어 표시·발화 중 갱신 p95 +0.10초 상한을 적용한다. 허용 범위에 들더라도 정확도 개선이 작고 첫 표시·CPU·수정량에서 불리하면 운영을 바꾸지 않는다.
- 고속 스크리닝은 정확도·토큰·경계 비교에 쓴다. 실제 지연과 자원 판단에 1배속을 사용한다. 최종 후보는 1~2개까지 확대한다. 홀드아웃은 보존한다.

## 명령

```bash
bash experiments/zipformer_b5_2/run.sh screen
bash experiments/zipformer_b5_2/run.sh compare onset h0 0 0.25 off fast
bash experiments/zipformer_b5_2/run.sh compare pilot b0 2 0.25 off fast
```

`screen`은 보존한 B0 및 B5-1의 0.25 결과에 신규 비교를 더한다. `compare`의 인자는 자료, 백엔드, 최대 활성 경로(0이면 Greedy), blank penalty, gain, 공급 모드 순이다. 파생 TOML은 실행 폴더의 `configs/`에 보존한다. `custom` 자료는 `B5_MANIFEST`와 `B5_TAG`를 지정한다. `B5_GAP` 기본값은 2초이며 기존 평가기가 지원하는 간격을 사용한다. 재시험은 별도 `B5_TAG` 또는 `B5_OUT`을 사용한다.

`prepare.py`는 기존 개발 WAV와 ESC-50 공개 환경 잡음 일부로 별도 개발군을 만든다. Host의 기존 FFmpeg를 사용한다. 파생 음원은 보고서의 출처 및 해시와 함께 로컬 결과 폴더에 보관한다.

```bash
out=results/optimization/zipformer-b5-2-20261201-01
PYTHONPATH=src .venv/bin/python -B experiments/zipformer_b5_2/prepare.py "$out/inputs"
```

환경 잡음은 ESC-50의 키보드 타건·비·엔진·세탁기 녹음을 사용한다. 저음량으로 조정한 잡음만 있는 자료와 동일한 개발 음성의 음량 변화·환경 잡음 혼합판을 함께 둔다. 첫 1초를 −24dB, 다음 1초를 dB 선형으로 정상 음량까지 올리고, 혼합한 잡음은 원 음성 전체 RMS 기준 +10dB SNR이다. 실제 발화 시작의 순간 SNR은 이 값보다 낮을 수 있다. 실환경에서 동시 수집한 음성은 아니며 이 네 녹음에 한정한다. [ESC-50 원본과 라이선스](https://github.com/karolpiczak/ESC-50/tree/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6)

`compare.py`는 `{"비교 이름": ["기준 실행 경로", "후보 실행 경로"]}` 형식의 JSON을 받는다. PCM·원음 순서·프레임·간격과 모든 모델 파일 해시가 같아야 한다. 구형 B1/B4 아카이브의 공급 간격은 보존된 producer 이벤트에서 확인한다. 고속과 1배속 사이에서는 시계 비교를 하지 않는다.

```bash
PYTHONPATH=src .venv/bin/python -B experiments/zipformer_b5_2/compare.py "$out/pair-plan.json" \
  --low-volume data/evaluation/zipformer-e0-20261130-01/low-volume.jsonl
```

장문 CPU 비교는 B2의 보존 ORT hook을 `tools profile-zipformer --ort-hook`으로 재사용한다. 실제 1배속은 `tools subtitle-metrics`로 단어 지연과 갱신 공백을 집계하고 `tools stream-parity <1배속> <고속>`로 이벤트·토큰·경계를 비교한다. [B2 계측 범위](../../results/summaries/zipformer-b2-20261130.md)
