# B16·B17 장시간 WAV와 자원 제한 검증

기준 V1.2는 `edge-asr-v1.2`다. 장문 30분 28초와 반복 대화 1·3시간은 서로 다른 입력이다. 반복 자료의 CER는 같은 목록의 회귀에 사용한다. Host 입력 준비 메모리, Studio 서버 재조회와 실제 RP5 추론은 각각 별도 프로세스로 측정한다.

## Host 재현

```bash
d=results/optimization/zipformer-b16-20261204-01
mkdir -p "$d"
PYTHONPATH=src:. .venv/bin/python -Bm experiments.zipformer_b16.inputs "$d/inputs"
base=$(mktemp -d)
git archive edge-asr-v1.2 src | tar -x -C "$base"
for arm in v12 candidate; do
  source=src
  if [ "$arm" = v12 ]; then source="$base/src"; fi
  PYTHONPATH="$source:." .venv/bin/python -Bm experiments.zipformer_b16.track_probe \
    data/evaluation/zipformer-e0-20261130-01/stress.jsonl "$d/input-$arm.json"
  for seconds in 3600 10800; do
    PYTHONPATH="$source:." .venv/bin/python -Bm experiments.zipformer_b16.track_probe \
      "$d/inputs/$seconds.jsonl" "$d/input-$seconds-$arm.json"
  done
done
```

Host 실제 1배속 5개 대조는 다음 명령으로 재현한다. 원래 실행은 `$d/paired-{v12,candidate}-paced`에 보존돼 있다.

```bash
bash experiments/zipformer_b16/paired.sh "$d/paired-repeat" \
  results/optimization/zipformer-b13-20261204-01/host/replay-env/bin/python
```

`viewer_probe.py <기존 실행 디렉터리> <새 출력 JSON>`은 완료된 기록의 PSS와 5개 cursor 응답을 검산한다. 페이지 압축 후보는 연구용 패치로 보존한다. 별도 실험용 소스 사본에 `viewer-pages.patch`를 적용하고 사본의 `src`와 프로젝트 루트를 PYTHONPATH에 둔다. 본 프로젝트에서는 기본 Run을 사용한다.

## RP5 재개

Host 검증 및 main 동기화 후 새 실행 폴더를 사용한다. 입력의 원음 경로와 모델 해시는 Host와 같아야 한다. 첫 30분에는 원음 사전 준비 방식의 동등성을 확인한다. 보존 태그와 후보를 별도 소스 사본에서 같은 입력·기록 수준으로 실행한다. 보드의 실행 자산은 기존 경로를 사용한다. 복구 태그에서 긴 시험을 할 때에는 동일한 가드와 계측 코드를 양쪽에 사용하고 `dataset.py`만 태그 버전으로 대조한다. [동기화·회수](../../docs/guides/deployment.md)

```bash
d=results/optimization/zipformer-b16-20261204-01
mkdir -p "$d"
PYTHONPATH=src:. .venv/bin/python -Bm experiments.zipformer_b16.inputs "$d/inputs"
bash experiments/zipformer_b16/run.sh "$d/soak30" data/evaluation/zipformer-e0-20261130-01/stress.jsonl 0 2700
bash experiments/zipformer_b16/run.sh "$d/soak60" "$d/inputs/3600.jsonl" 2 6000
bash experiments/zipformer_b16/run.sh "$d/soak180" "$d/inputs/10800.jsonl" 2 14400
```

각 실행 종료 후 보호 상태, worker와 feeder의 완료, 최종 본문, backlog, 초당 클럭·온도, 10초 PSS 및 5분 Decode 창을 확인하고 다음 단계로 진행한다. 출력 폴더가 이미 있으면 중단한다. 평가 하나만 실행하고 4GiB 주소 공간 제한 및 firmware 보호를 유지한다. 80°C, 전압·제한, 커널 저장장치 오류, 2GiB 미만 여유 공간에서 중단한다. 30초마다 결과 크기를 검사하며 4GiB에서 중단한다. 긴 시험에서는 전체 native 토큰 스냅샷을 끄고 짧은 동등성 대조에서 별도로 기록한다. 재생 종료 뒤 채점·종료 시간도 외부 제한에 포함한다.

8번째 인자는 메모리 상한, 9번째 인자는 재생 소스(`candidate` 또는 `v12`), 10번째 인자는 실행 방식(`paced`, `trace`, `fast`)이다. `v12`는 복구 태그에서 내보낸 Python 소스를 같은 보드의 모델·Kiwi·런타임·열 가드에서 실행한다. 실제 재생 소스의 커밋은 `replay-commit.txt`에 있다. `trace`는 같은 1배속 자막 경로에서 native 토큰을 추가 기록한다. `fast`는 대기 없는 공급의 처리량 확인에 사용하며 Kiwi와 자막 지연 평가는 1배속으로 측정한다. `track_probe`는 별도 과정에서 WAV 준비 시간, 최대 RSS, 20ms 표본의 최대 PSS를 저장한다.

B17은 같은 짧은 `paced.jsonl`부터 시험한다. 아래 인자는 CPU 상한(kHz), 사용 코어, 추론 스레드, 메모리 상한이다. 마지막 인자를 생략하면 별도 cgroup 상한을 적용하지 않는다. `taskset`은 재생 워커와 그 자식에 적용되며 감독 프로세스는 범위 밖에 있다.

```bash
paired=results/optimization/zipformer-b5-2-20261201-01/inputs/paced.jsonl
bash experiments/zipformer_b16/run.sh "$d/standard" "$paired" 2 600 1500000 0-3 2
bash experiments/zipformer_b16/run.sh "$d/two-cores" "$paired" 2 600 1500000 0-1 2
bash experiments/zipformer_b16/run.sh "$d/one-thread" "$paired" 2 600 1500000 0-1 1
bash experiments/zipformer_b16/run.sh "$d/one-core" "$paired" 2 600 1500000 0 1
```

클럭만 바꿀 때는 sysfs 지원 목록의 값을 사용한다. 메모리만 바꿀 때는 위 standard에 `2G`, `1536M`, `1G`를 각각 지정한다. 사용자 systemd scope가 위임되지 않은 장비에서는 해당 시험을 보류한다. 물리 RAM 판정에는 커널·캐시·Studio·원격 세션 여유도 필요하다. 최저 조건의 후보 선정에는 장시간 시험과 전사·경계 대조가 모두 필요하다.

`PYTHONPATH=src:. .venv/bin/python -Bm experiments.zipformer_b16.report results/summaries`는 보존 영수증, Host 실험과 40개 holdout 해시를 검증해 4개 JSON을 갱신한다. [장시간 결과](../../results/summaries/zipformer-b16-20261204.md) · [최소 조건](../../results/summaries/zipformer-b17-20261204.md)

B19 회수 결과는 `PYTHONPATH=src:. .venv/bin/python -Bm experiments.zipformer_b16.final_report <회수 루트> <RP5 SHA-256 목록> <새 요약 JSON>`으로 집계한다. SHA-256 목록의 경로는 회수 루트 기준이다. 본문·타임스탬프·공급 좌표의 전수 대조는 회수한 원시 자료로 수행하고 공개 요약에는 판정과 수치만 남긴다.
