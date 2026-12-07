# B20 V1.3 데이터셋 평가와 마이크 검산

RP5의 고정 WAV를 B16의 `run.sh`에 전달합니다. 컬렉션에 이미 있던 자료는 기존 manifest와 무음 간격을 사용합니다. B8 독립 49개는 서울 13개와 Common Voice 36개를 각각 실행합니다. B19의 대표 5개와 30분·1시간·3시간은 보존한 원시 기록을 사용합니다.

```bash
d=results/optimization/zipformer-b20-20261207-01
bash experiments/zipformer_b16/run.sh "$d/pilot" \
  data/evaluation/zipformer-e0-20261130-01/pilot.jsonl 2 1800 1500000 0-3 2 unlimited candidate trace
```

`trials.tsv`에는 데이터셋 키, manifest, 파일 사이 무음(초)을 탭으로 나눠 남깁니다. `trace`는 원음과 native 토큰·타임스탬프를 보존하는 실제 1배속 설정입니다. 모델·표시 설정은 V1.3과 같습니다. 원시 회수본의 경로와 해시를 확인한 뒤 다음 명령으로 본문을 제외한 요약을 만듭니다.

```bash
PYTHONPATH=src:. .venv/bin/python -Bm experiments.zipformer_b20.report \
  "$d/rp5" "$d/verification/rp5.sha256" "$d/verification/metrics.json" \
  --b19 results/summaries/zipformer-b19-20261207.json
```

B15 잡음 혼합 5개는 동일 WAV를 새 B20 입력 경로에 복사하고 기존 파일별 SHA-256을 확인합니다. B15 동결 FLEURS 40개는 기존 독립 자산으로 보존합니다. 마이크 실측은 물리 장치의 ALSA 접속 여부를 확인합니다. 디지털 PCM을 주입한 검사는 수집기부터 모델·Studio까지의 통합 검증 범위로 기록합니다. [마이크 사용법](../../docs/guides/listener.md#rp5-usb-마이크)
