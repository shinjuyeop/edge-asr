# B15 한국어 문맥·입력·표시 대조

기준은 V1.2 태그 `eee69db`다. 외부 말뭉치 학습과 사용자 용어 등록 없이 기존 Kiwi cong 점수를 사용한다. 개발 파일럿에서만 가중치를 고르고 동점은 가장 작은 값을 고른다. 4경로 탐색은 발화 전체에 걸쳐 같은 Encoder 출력을 사용하며 운영 Greedy와 독립 프로세스에서 도는 Host ORT 진단이다. 후보 문자열, 음향 경로 점수, Kiwi 점수, 치환·삽입·삭제와 계산 시간은 로컬 출력에 남긴다.

다음 명령은 저장소 루트, 기존 B12-C·B13 Host 환경 및 새 출력 디렉터리를 사용한다. 같은 동결본 검증은 `freeze.json`의 manifest 해시와 [공유 명세](../../results/summaries/zipformer-b15-20261204.json)의 개별 PCM 해시로 한다. 동결 당시의 제외 목록 74개를 재현해야 같은 표본을 다시 선정할 수 있다. 이미 동결된 자료로 다시 선정하거나 모델을 튜닝하지 않는다.

```bash
d=results/optimization/zipformer-b15-20261204-01/host
mkdir -p "$d"
PYTHONPATH=src:. .venv/bin/python -Bm experiments.zipformer_b14.independent \
  data/evaluation/zipformer-b15-20261204-01 --b15-fleurs-only
e=data/evaluation/zipformer-e0-20261130-01
q=results/optimization/zipformer-b12c-20261204-01/host/quant-env/bin/python
PYTHONPATH=runtimes/zipformer-caption-kiwi-0.25/host:src:. OPENBLAS_NUM_THREADS=1 \
  "$q" -Bm experiments.zipformer_b15.context "$d/context" "$e/pilot.jsonl" \
  results/optimization/zipformer-b13-20261204-01/host/onset-audit-from-rp5.jsonl \
  "$e/low-volume.jsonl" "$e/silence.jsonl"
bash experiments/zipformer_b15/noise.sh "$d/noise-02" \
  results/optimization/zipformer-b13-20261204-01/host/replay-env/bin/python
```

원본/필터 두 목록은 동일 PCM에서 출발하며 필터의 출력만 달라진다. 잡음은 원음 처음부터 10dB SNR로 혼합한 뒤 필요한 경우 두 신호에 동일한 피크 보정을 적용한다. HP60은 파일마다 초기 상태 0에서 시작하는 인과적 단극 필터다. 파일 사이에는 2초 무음이 있다. 최초 실행은 주소 공간 제한 누락으로 추론 전에 중단했고, 제한을 적용한 두 번째 실행을 채점했다.

`prefix.py`는 저장된 부분 이벤트가 도착할 때만 직전 0.64초 동안 유지된 4자 이상 공통 접두부를 표시 후보로 센다. 전용 타이머나 native 확정은 만들지 않는다. 개발 게이트는 파일럿 +0.3%p, 문두·저음량 각각 +0.5%p, 신규 연속 3자 문두 삭제·빈 전사·잡음 허위 자막과 실패 0건이다. [결과와 판정](../../results/summaries/zipformer-b15-20261204.md)
