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
