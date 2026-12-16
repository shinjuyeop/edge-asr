# RP5 소스 동기화와 실행

## 인수인계 체크리스트

- **새 장비에서 자막 실행**은 [빠른 설치](setup.md)만 진행합니다. [첫 실행 프로필](../../configs/listener_quickstart.toml)은 [운영 프로필](../../configs/listener_zipformer_b14.toml)과 같은 추론·자막·CPU 설정을 쓰고 공식 샘플과 전용 Python 환경을 참조합니다. 별도 개발 PC나 과거 실험 자료는 필요하지 않습니다.
- **개발 인계**는 [현재 상태](../status.md), [구조](../reference/architecture.md), [개발 절차](../../CONTRIBUTING.md) 순으로 확인합니다. 양쪽의 `git status --short --branch`와 `git rev-parse HEAD`를 기록합니다. 운영 복구 태그 `edge-asr-v1.3`은 새 설치 스크립트 추가 전 버전입니다. 새 설치에는 최신 main을 사용합니다.
- **기존 실험 재생**에는 [연구용 목록](../../configs/zipformer/comparison_collection.toml)이 참조하는 `data/`의 원음·정답, `results/optimization/`의 실행별 기록, `results/listener/`의 색인·입력 정보가 필요합니다. Git에서 제공하는 [요약](../../results/summaries/README.md)과 구분합니다. 기존 장비에서 공유 가능한 자료의 상대 경로와 해시를 대조합니다. 개인 녹음, 비공개 데이터, SSH 키와 가상환경은 일괄 전달하지 않습니다.
- **기존 연구 환경 갱신**은 아래 순서를 따릅니다. 실행 중인 평가가 끝난 뒤에만 서버를 교체합니다. 새 목록과 연구용 목록은 모두 8765를 사용합니다.

공통 저장소는 [shinjuyeop/edge-asr](https://github.com/shinjuyeop/edge-asr)입니다. **Git 소스 동기화 + 장비별 가상환경 + 별도 모델/native 자산**으로 실행합니다. RP5에 직접 연결한 USB 마이크는 main의 Studio에서 선택합니다. [환경 기록](../reference/environment.md) · [개발 절차](../../CONTRIBUTING.md) · [USB 마이크 사용](listener.md#rp5-usb-마이크)

| 장비 | 작업 경로 | 역할 |
| --- | --- | --- |
| Host | `/d/shin/edge-asr` | 구현·테스트·main 반영·push |
| RP5 | `/home/deepet/projects/edge-asr` | main 동기화·실제 추론·벤치마크 |

모델·음원·가상환경·외부 엔진은 같은 작업 폴더 안에 두되 Git에서 제외합니다. 기존 환경·자산은 그대로 사용합니다. 과거 다중 폴더 통합은 완료했으므로 [일회성 통합 절차](../archive/consolidation.md)를 반복하지 않습니다.

## 업데이트 순서

1. Host에서 작업 브랜치의 변경과 [Host 검사](../../tests/README.md)를 마칩니다.
2. 검사 후 main에 반영·push하고 커밋을 확인합니다.
3. RP5에서 실행 중인 실험이 없을 때 아래 명령으로 소스만 갱신합니다.
4. 추론 동작을 바꾼 경우 필요한 실제 추론을 새 실행 ID로 수행합니다. 문서 수정만으로 모델 추론을 반복하지 않습니다.

```bash
# Host: 현재 소스 확인
git status --short
git rev-parse HEAD

# RP5: 실행 중인 실험이 없을 때만 수행
cd /home/deepet/projects/edge-asr &&
git pull --ff-only origin main &&
git rev-parse HEAD &&
sha256sum -c experiments/m1_zipformer/SHA256SUMS
```

Host와 RP5의 HEAD가 같아도 OS·패키지·자산·native 빌드가 같은 것은 아닙니다. Git pull은 Python 환경·모델을 갱신하지 않습니다. 실행 중에는 pull·checkout·패키지 변경을 하지 않습니다.

V1.3은 [Zipformer 운영 실행](zipformer.md#b8-운영-실행)을 따릅니다. Qwen 회귀는 [기존 실행 안내](qwen3_optimization.md#현재-개발용-대표-명령)를 사용합니다. `scripts/benchmark_zipformer.py`와 `tools repeat-zipformer`는 과거 M1 재현용입니다.

## SSH와 자산·결과 전달

기존 Host는 원격 실행과 결과 회수에 `rp5` SSH 별칭을 사용합니다. 먼저 아래 명령으로 연결을 확인하세요. SSH 접속 설정은 장비별로 준비합니다. 개인 키·비밀번호·개인 접속 설정은 저장소에 넣지 않습니다.

```bash
ssh -o BatchMode=yes -o ConnectTimeout=10 rp5 \
  'cd /home/deepet/projects/edge-asr && .venv/bin/python scripts/edge_asr.py env'
```

Git은 소스·설정·문서·검토한 요약을 전달합니다. 모델·음원·원시 결과는 필요한 실행 폴더만 SSH/rsync로 전달합니다. 예를 들어 Host에서 **새 회수 경로**를 정하고 다음 형식으로 실행합니다.

```bash
mkdir -p "results/optimization/opt3/<새회수ID>"
rsync -rz --ignore-existing \
  "rp5:/home/deepet/projects/edge-asr/results/optimization/opt3/<실행ID>/" \
  "results/optimization/opt3/<새회수ID>/"
```

`<...>`는 실제 경로로 바꿉니다. `--ignore-existing`는 다른 내용의 기존 파일도 교체하지 않으므로 회수 후 실행 영수증·해시를 대조합니다. 데이터 준비·전달은 [데이터 안내](datasets.md), 고정100개는 [준비·검증 안내](../research/fixed100.md)를 따릅니다.

## 실험 결과 회수와 RP5 정리

1. 실행이 끝나면 RP5 원시 결과의 상대 경로, 크기와 파일별 SHA-256을 기록합니다. 개발 PC에서 같은 경로의 파일을 대조하고 누락분을 회수합니다. 같은 경로의 내용이 다르면 개발 PC 파일을 보존하고 RP5 사본을 별도 회수 경로에 저장해 검증합니다.
2. RP5에서 실행 중인 작업, 청취 서버의 등록 기록과 입력, 평가 명령, 다음 실험의 PCM·계측·설정·진단 경로를 확인합니다. 모델·추론 엔진·가상환경·평가 데이터와 참조 여부가 불명확한 파일은 RP5에 보존합니다.
3. SHA-256이 일치하고 RP5에서 쓸 곳이 없는 과거 원시 결과의 목록과 예상 확보 용량을 확인합니다. 삭제 직전에 파일이 바뀌지 않았는지 다시 확인하고 목록의 파일만 정리합니다. 개발 PC에 해시 목록·회수 경로·삭제 목록과 전후 용량을 남깁니다.

## GitHub 인증과 새 장비

RP5 origin의 SSH 인증을 사용할 수 없을 때 공개 HTTPS로 소스만 받을 수 있습니다. origin·키·환경 설정은 바꾸지 않습니다.

```bash
GIT_TERMINAL_PROMPT=0 git fetch --no-tags \
  https://github.com/shinjuyeop/edge-asr.git main:refs/remotes/origin/main &&
git merge --ff-only origin/main
```

새 장비에는 새 프로젝트 폴더에 clone하고 [환경 준비](setup.md)를 진행합니다. 기존 RP5에는 clone이나 환경 초기화를 반복하지 않습니다. 과거 원시 `benchmarks/runs/`와 `.local-backups/`는 보존합니다.

`scripts/deploy_rp5.sh`는 과거 rsync 배포 재현용입니다. 현재 업데이트 절차는 위 Git 동기화이며, 이 스크립트로 새로운 운영 폴더를 계속 만들지 않습니다.

## 설치 확인과 복구

### 새 설치와 업데이트

`bash install.sh`로 만든 환경은 `.venv-studio`입니다. [설치 진단](setup.md#서버를-열지-않고-진단하기)은 서버가 꺼진 상태에서 실행합니다. 업데이트는 진행 중인 평가와 서버가 모두 끝난 뒤에 진행합니다. 로컬 변경이 있으면 먼저 보존하고 해당 변경의 처리 방침을 확인합니다.

```bash
git status --short --branch
git rev-parse HEAD
```

변경이 없는 main 작업 폴더에서만 아래 명령을 이어서 실행합니다.

```bash
git pull --ff-only origin main &&
bash install.sh &&
bash start.sh --check-rp5 &&
bash start.sh
```

업데이트 후 복구해야 하면 기존 경로를 보존하고 별도 clone에서 기록해 둔 이전 커밋으로 `git switch --detach <커밋>`을 실행합니다. 그 커밋의 README를 따르세요. `edge-asr-v1.3`에는 첫 설치 스크립트가 없습니다.

### 기존 연구 환경

기존 연구용 `.venv`와 `runtimes/`를 유지하는 장비만 다음 명령을 사용합니다. [운영 실행](zipformer.md#b8-운영-실행)을 참고해 모델 파일과 장비 상태를 확인합니다.

```bash
sha256sum -c experiments/zipformer_b16/model.sha256
.venv/bin/python scripts/edge_asr.py check-config --evaluation configs/zipformer/cpu-efficient-blank025.toml
df -h .
vcgencmd get_throttled
cat /sys/devices/system/cpu/cpufreq/policy0/scaling_{max_freq,governor}
```

모델 해시가 다르면 해당 실행을 중단하고 Host의 검증된 파일과 상대 경로를 대조한다. 공간 부족 시 진행 중인 실험과 Studio 참조 경로를 확인한 뒤 위 회수 절차를 따른다. 터널 단절 후에는 기존 평가 상태를 확인하고 [8765 청취 명령](listener.md)으로 다시 연결한다. 서버 중단 시 완료된 기록은 같은 컬렉션에서 다시 열 수 있다. 재부팅 뒤에도 수동 실행한다. 운영 태그는 `edge-asr-v1.3`이다. V1.2로 돌아갈 때는 현재 평가가 끝난 뒤 8765 서버를 종료하고 RP5 저장소 루트에서 `git switch --detach edge-asr-v1.2`를 실행한다. 태그 내 `configs/listener_zipformer_b14.toml`을 사용해 같은 포트에서 Studio를 시작한다. 현재 운영으로 복귀하려면 평가와 서버를 종료한 뒤 `git switch main`과 위 동기화 절차를 적용한다. 모델과 원시 결과에는 Git 체크아웃을 적용하지 않는다. [B19 검증](../../results/summaries/zipformer-b19-20261207.md)
