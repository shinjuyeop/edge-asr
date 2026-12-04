# B12-B · 냉각 변경과 저지연 스트리밍 후보

## 평가 순서

1. RP5의 NVMe·팬·전압·클럭·커널을 확인한다. 모델과 운영 태그의 해시를 검증한다. 새 저장장치 오류가 나타나면 후속 실행을 중단하고 완성된 증거를 회수한다.
2. 같은 92.943초 PCM으로 V1.1의 1.5·1.8·2.1·2.4GHz를 비교한다. 2스레드, 100ms PCM 공급, 320ms Encoder와 자막 정책을 고정한다. 고속 RTF와 1배속 발행 지연은 별도로 보고한다.
3. 1.5GHz에서 native 청크와 탐색 정책을 선별한다. L1에서 1.0%p 이상 악화되면 L2 취약 묶음과 재현성을 검토한다. 개발 자료의 유의미한 문두 삭제 또는 신규 빈 전사·무음 허위 전사가 남으면 운영 후보에서 제외한다. 이전 B12-A와 같은 PCM과 채점 규칙을 사용한다.
4. 지연 이득이 있고 정확도·coverage가 유지되는 후보만 L3, 새 독립 자료와 30분 지속 평가로 확대한다. 기존 L4는 선별 및 튜닝에 사용하지 않는다. V1.1의 고클럭은 모델 변경과 별도로 판단한다.

```bash
B12_OUT="$clock_results" bash experiments/zipformer_b12b/clock.sh
B12_OUT="$screen_results" bash experiments/zipformer_b12b/screen.sh models
B12_OUT="$screen_results" bash experiments/zipformer_b12b/screen.sh decoder
```

`clock.sh`의 10초 PMIC 표본은 VDD_CORE 전류·전압 및 5V 입력 전압이다. 전류와 전압을 곱한 CPU 코어 레일의 근사 전력과 총 입력 전력은 범위가 다르다. 공개 자산 배치와 분석 명령은 결과 보고서에서 연결한다.
