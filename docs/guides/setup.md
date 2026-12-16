# 설치와 개발 환경 준비

## 새 RP5에서 V1.3 실행

[README의 설치 명령](../../README.md#새-raspberry-pi-5에서-시작하기)을 사용합니다. 기존 평가와 분리된 새 Git 작업 폴더를 권장합니다. ZIP으로 풀면 실행 기록에 필요한 커밋 정보가 없습니다. 브라우저 마이크용 소켓 경로가 길어지지 않게 `~/edge-asr`처럼 짧은 경로를 사용하세요.

1. Raspberry Pi OS 64비트에서 `uname -m`이 `aarch64`인지 확인합니다. Git, Python과 해당 버전의 venv가 필요합니다. USB 마이크에는 `alsa-utils`가 필요합니다. 서버는 일반 사용자로 실행합니다.
2. `bash install.sh`는 `python3.11`, 다음으로 `python3`를 찾아 `.venv-studio`에 [Zipformer·Kiwi 의존성](../../pyproject.toml)을 설치합니다. 다른 경로는 `PYTHON=/경로/python3.11 bash install.sh`로 첫 설치 때 지정합니다. 시스템 Python과 개발용 `.venv`는 유지합니다.
3. [공개 모델](https://huggingface.co/kangkyu/icefall-asr-ko-streaming-zipformer-174m/tree/f0e73b1653c3ea75898c6d949dd71c690c9121da)의 INT8 ONNX 3개와 토큰을 [B8 해시](../../configs/zipformer/b8-validation.toml)에 맞춰 준비합니다. 최대 1MiB씩 임시 파일에 기록하고 해시가 일치한 파일만 설치합니다. [공식 예제](../../src/edge_asr/tools/data/official_sample.py)의 WAV·정답은 `data/evaluation/official-test0.jsonl`로 연결합니다. Kiwi 모델도 [B7 기록](../../results/summaries/zipformer-b7-20261201.json)의 해시와 대조합니다.
4. `bash start.sh`는 네트워크 다운로드 없이 파일과 Kiwi를 확인하고 [첫 실행 목록](../../configs/zipformer/quickstart.toml)으로 서버를 엽니다. RP5의 열 계측과 클럭 설정 권한을 확인합니다. 추론 동안 [기존 가드](../../experiments/zipformer_b5_1/run.sh)가 CPU 상한을 1.5GHz로 맞추고 종료 시 복원합니다. `sudo -n tee`로 상한 파일을 쓸 수 있는 계정이 필요합니다. 스크립트는 sudo 권한을 변경하지 않습니다.
5. [청취·라이브](http://127.0.0.1:8765/#listener)에서 예제 하나를 재생해 부분 자막과 띄어쓰기를 적용한 확정 자막을 확인합니다. 같은 샘플로 워밍업하므로 이 결과는 동작 확인에만 사용합니다. 마이크는 [입력 장치 안내](listener.md)를 따릅니다. 실행이 끝나면 터미널에서 Ctrl+C로 서버를 종료합니다.

### 서버를 열지 않고 진단하기

`bash start.sh --check`는 현재 폴더의 패키지 버전, 모델과 CPU 설정 해시, 공식 샘플과 목록, Kiwi 초기화, Git 커밋과 8765 포트를 확인합니다. RP5가 감지되면 장비 조건도 검사하고 추론을 막는 미커밋 변경이 있으면 알립니다. Host에서는 보드 검사를 생략했다고 표시합니다.

`bash start.sh --check-rp5`는 RP5가 없거나 추론 실행에 필요한 깨끗한 Git 작업 트리가 아니면 실패합니다. 64비트 환경, 필수 명령, 전압·온도 계측, 1.5GHz 지원과 sudo 권한 목록을 확인합니다. 권한 조회는 실제 쓰기 성공을 보장하지 않습니다. 두 명령은 서버 시작, 모델 다운로드, 실제 음성 추론이나 CPU 설정 변경을 하지 않습니다. 성공 시 종료 코드는 0입니다.

**새 보드 인수 확인**은 다음 순서로 진행합니다.

1. `git rev-parse HEAD`와 `.venv-studio/bin/python scripts/edge_asr.py --version`을 기록합니다. `bash start.sh --check-rp5`가 통과하는지 확인합니다.
2. 서버 시작 전에 `cat /sys/devices/system/cpu/cpufreq/policy0/scaling_{max_freq,governor}` 값을 기록합니다.
3. `bash start.sh`로 시작해 공식 예제의 부분·확정 자막과 입력 드롭·실패 유무를 확인합니다. 실행 종료 뒤 2번의 값으로 복원됐는지 확인합니다.
4. 사용하는 마이크의 녹음·재생·내보내기를 확인합니다. 연결하지 않은 장치는 미검증으로 남깁니다. 녹음과 전사 파일을 공개 이슈에 첨부하지 않습니다.

### 다른 PC에서 접속

RP5에서 서버를 실행한 상태로 **브라우저를 사용할 PC**에서 아래 명령을 실행합니다. `user@raspberrypi.local`을 실제 계정과 주소로 바꾸고 터널을 유지합니다. 서버는 RP5의 루프백에만 바인딩됩니다.

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 user@raspberrypi.local
```

PC에서 [같은 주소](http://127.0.0.1:8765/#listener)를 엽니다. PC 마이크는 **마이크 → 브라우저 마이크**를 선택하고 권한을 허용합니다. 녹음과 전사는 RP5의 `results/optimization/opt3/microphone-*/`에 남습니다. 전달 전 녹음·전사 공유 범위를 확인하세요.

### 문제 해결

| 증상 | 확인할 항목 |
| --- | --- |
| Git 변경 사항으로 추론 차단 | `git status --short`로 추적 파일의 변경과 미추적 파일을 확인합니다. 수정 중인 작업은 보존하고, 배포에 사용할 커밋을 별도 clone에서 실행합니다. |
| 패키지 버전 불일치 | 전용 환경에서 `bash install.sh`를 다시 실행합니다. 개발용 `.venv`는 변경하지 않습니다. |
| 설치 중 venv 또는 wheel 오류 | Python 버전과 64비트 OS, 해당 Python의 venv 패키지, PyPI 연결을 확인합니다. |
| 다운로드 중단·파일 누락 | Hugging Face 연결을 확인하고 `bash install.sh`를 다시 실행합니다. 이미 일치하는 모델과 WAV는 재사용합니다. |
| SHA-256 또는 기존 목록 불일치 | 표시된 경로의 원본을 보존합니다. 새 clone에서 다시 설치해 비교합니다. |
| 열 계측 또는 CPU 상한 오류 | `vcgencmd get_throttled`, `cat /sys/devices/system/cpu/cpufreq/policy0/scaling_available_frequencies`, `sudo -n -l tee /sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq`를 확인합니다. 권한이 없으면 장비 관리자와 확인합니다. |
| 포트 사용 중 | `ss -ltnp 'sport = :8765'`로 기존 서버 또는 터널을 확인합니다. 진행 중인 평가가 끝난 뒤 서버를 종료하고 같은 포트에서 재시작합니다. |
| 실행 준비 실패 | `results/listener/inputs/<실행ID>/launcher.log`와 `results/optimization/opt3/<실행ID>/execution.json`, `worker.json`을 순서대로 확인합니다. |
| 연구 기록이 보이지 않음 | 새 설치에는 예제 한 개와 직접 만든 기록만 있습니다. [기존 자료 인수인계](deployment.md#인수인계-체크리스트)를 참고하세요. |

## 개발 및 기존 연구 환경

아래는 개발 PC와 기존 연구용 RP5의 `.venv`를 위한 절차입니다. 빠른 설치만 사용하는 장비는 위 절차로 충분합니다. 직접 확인한 OS·Python·패키지·외부 엔진 버전은 [환경 기록](../reference/environment.md), 개발 절차는 [CONTRIBUTING](../../CONTRIBUTING.md)을 확인합니다.

## 기존 환경에서 시작

이미 `.venv`가 있는 현재 Host와 RP5는 재생성·재설치 없이 체크아웃의 명령을 사용합니다.

```bash
.venv/bin/python --version
.venv/bin/python scripts/edge_asr.py env
.venv/bin/python scripts/edge_asr.py check-config --evaluation configs/gguf_realtime.toml
.venv/bin/python scripts/edge_asr.py tools list
```

Host의 모델 없는 검사에는 추론 패키지가 필요하지 않습니다. 실제 모델 실행·성능 판단은 RP5에서 수행합니다. 아래 개발용 명령은 모델·음원·런타임을 내려받지 않습니다.

## 새 Host 개발 환경

아래는 **새 clone에 `.venv`가 없을 때만** 실행합니다. Python 3.11 인터프리터를 먼저 준비하고 버전을 확인합니다. 현재 Host의 기본 `/usr/bin/python`은 3.10이므로 사용하지 않습니다. `python3.11`이 PATH에 없다면 별도 3.11 실행 경로를 지정합니다. 현재 Host의 3.11은 uv 관리 인터프리터입니다.

```bash
python3.11 --version
python3.11 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pip check
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
.venv/bin/ruff check src tests scripts native
.venv/bin/ruff format --check src tests scripts native
```

Linux 셸을 기준으로 합니다. 기본 코드와 테스트는 Python 3.11 표준 라이브러리를 사용하고 `dev` extra는 Ruff 0.14.14를 설치합니다. 별도 `ffmpeg`가 있으면 합성 음원 변환 검사도 실행되며, 없으면 해당 검사의 생략 이유를 확인합니다. native 검사에 필요한 선택 헤더와 명령은 [테스트 안내](../../tests/README.md)에 있습니다.

기존 Host에는 Ruff가 사용자 도구로 설치되어 있어 `ruff` 명령을 사용합니다. 기존 `.venv`에 이를 다시 설치할 필요는 없습니다. 모델 다운로드·RP5 접속 없이 이 단계까지 개발을 시작할 수 있습니다.

## 기존 RP5의 Qwen 회귀 준비

현재 RP5는 Debian 13·ARM64·별도 Python 3.11.18 환경입니다. 기본 `python3`는 3.13.5이며 프로젝트 실행에는 기존 `.venv/bin/python`을 명시합니다. [소스 동기화 안내](deployment.md)로 main 커밋을 맞춘 뒤 [Qwen 대표 명령](qwen3_optimization.md#현재-개발용-대표-명령)을 사용합니다.

| 필요한 항목 | 현재 경로·준비 안내 |
| --- | --- |
| Python 환경 | 현재 `.venv`의 패키지는 [환경 기록](../reference/environment.md#가상환경별-용도) 참고 |
| GGUF 모델·자산 명세 | [공유 설정](../../configs/gguf_realtime.toml)의 `model.path`, [GGUF 자산·평가 계약](../research/opt2_gguf.md) |
| GGUF bridge·빌드 명세 | [공유 설정](../../configs/gguf_realtime.toml)의 `model.runtime_library`·`model.runtime_manifest`, [현재 빌드 안내](qwen3_optimization.md#환경과-설정), [native 빌드](../../native/README.md) |
| 확률 VAD 모델 | `models/silero-vad-k2-20261029/silero_vad.onnx`, [VAD 준비 기록](../archive/model-comparison/m31_online_vad.md) |
| 평가 음원·정답 | `data/evaluation/edge100-20261109-01/`, [고정100개 준비·검증](../research/fixed100.md) |
| 모델 설정·연속 입력 옵션 | [configs/gguf_realtime.toml](../../configs/gguf_realtime.toml), [대표 명령](qwen3_optimization.md#현재-개발용-대표-명령) |

Qwen 회귀에는 별도 자산이 필요합니다. Python 3.11·필요한 패키지·모델·음원·고정 엔진을 별도로 준비하고 해시·설정·빌드를 확인합니다. 장비나 빌드 경로가 달라지면 별도 설정·빌드 ID를 사용합니다. Host 가상환경이나 x86_64 바이너리를 ARM64로 복사하지 않습니다.

## 새 후보 환경과 과거 재현

새 후보 환경이 필요한 경우에만 기존 환경과 다른 이름으로 만듭니다. 의존성은 [pyproject.toml](../../pyproject.toml)의 선택 extra로 구분합니다.

| extra | 용도 |
| --- | --- |
| `dev` | Host 정적 검사 |
| `vad-probability` | NumPy·Python ONNX Runtime 기반 VAD. GGUF 엔진은 별도 native 빌드 |
| `qwen3` | Qwen ONNX용 sherpa-onnx·NumPy |
| `zipformer`, `kiwi` | V1.3 추론기와 띄어쓰기 |
| `sensevoice` | 이전 비교 모델 재현 |

현재 GGUF+VAD는 준비된 `.venv`를 그대로 사용합니다. ONNX 전용 `.venv-qwen3-onnx-20261106-01`과 ONNX+VAD `.venv-qwen3-vad-20261106-01`도 보존합니다. 선택 extra의 직접 의존성 고정만으로 전체 환경 lock이 되지는 않으며 새 환경의 설치·로딩·실제 추론은 별도로 확인해야 합니다.

기존 ONNX 환경의 다운로드·wheel 해시·설치·freeze 기록은 `results/maintenance/qwen3-20261106-01/`, 별도 ONNX+VAD 환경 기록은 `results/maintenance/qwen3-realtime-20261106-01/`에 있습니다. [이전 Qwen 설치 기록](../archive/model-comparison/qwen3_deployment.md)을 참고합니다. 새 환경 기록은 [환경 문서 갱신 절차](../reference/environment.md#환경-기록-갱신)를 따릅니다.
