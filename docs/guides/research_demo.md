# 최종 연구 발표 시연 영상

A는 위에서부터 **Ground Truth → Zipformer V1.3 (CPU Only) → Qwen3-ASR P8** 순으로 보여 준다. B는 같은 Ground Truth와 Zipformer만 보여 준다. 각 자막 영역은 한 번에 두 줄까지 표시한다. 두 영상은 Raspberry Pi 5의 1배속 기록과 실제 원음을 사용하고 끝 5초에 시연 구간의 결과를 보여 준다.

## 음원 선정

서울말뭉치 자연발화 `seoul-s27f32f2-u0355-0383`에서 화자가 **문장 구조에 관심을 두다가 의미와 표현에 관심을 갖게 된 과정**을 설명하는 구간을 골랐다. 원음은 43.284초다. 외국 인명이 나오는 앞 대목 이후부터 발췌했다. 한 화자의 연속 발화와 단어 주석이 있고, 앞뒤 모두 주석 단어를 자르지 않는 범위에서 Qwen P8의 기존 확정 경계와 맞출 수 있다. Qwen 원음 좌표의 253,289~945,832프레임을 보존했다. 끝 1,871프레임은 Qwen 파일럿에 들어 있던 영점 PCM이다.

| 검토한 후보 | 선택에 영향을 준 특성 |
| --- | --- |
| 여행 경험 발췌, 46.00초 | 기존 파일럿의 동일 전체 PCM과 주석을 갖췄다. 외국 지명이 자막 차이의 주요 부분이었다. |
| 가족 이야기 발췌, 39.75초 | 자연발화였으며 기존 기록에서 Qwen 27.21%, Zipformer 14.97% CER를 관측했다. 두 실행의 파일 간 여백이 달랐다. |
| 한국어 연속 낭독 후보 | 정확한 PCM 대조와 원문이 있는 구간을 찾았다. 여러 단문을 연결한 자료라 이어지는 이야기와 단어 음향 주석을 확보하기 어려웠다. |
| **문장과 의미 이야기 발췌, 43.28초** | 단어 주석과 연속된 한국어 발화를 보존했다. Qwen P8의 저장 확정본과 대조할 수 있도록 같은 PCM으로 Zipformer V1.3를 RP5에서 1배속 재평가했다. |

[Studio 비교 목록](../../configs/zipformer/comparison_collection.toml) · [긴 발화 자료 구성](../research/longform.md)

선정 WAV의 통합 음량은 −22.7 LUFS, true peak는 −3.0 dBFS다. 발표본은 AAC 인코딩 전 동일 PCM을 사용한다. 음량과 재생 신호를 확인했으며 별도의 사람 청취 평가는 남아 있다.

## 시연 구간의 실측

| 지표 | Zipformer V1.3 (CPU Only) | Qwen3-ASR P8 |
| --- | ---: | ---: |
| 확정 CER (`ko_cer_v1`) | 5.49% (13/237자) | 6.33% (15/237자) |
| 공통 단어 끝→표시 p50 / p95 | 0.63 / 0.85초 | 4.72 / 8.03초 |
| 최신 자막 갱신 간격 p50 / p95 | 0.32 / 0.64초 | 2.72 / 7.25초 |
| 발췌 시작→첫 본문 발행 | 0.867초 | 6.603초 |
| 발췌 PCM 끝→마지막 확정 발행 | 0.134초 | 2.950초 |
| 발췌의 실패 / 요청 취소 | 0 / 0 | 0 / 0 |
| 입력 드롭 (각 전체 실행) | 0 | 0 |
| 발췌의 열 제한 표본 / 최고 온도 | 0/42 · 48.50°C | 45/45 · 90.30°C |

CER는 발췌에 속한 확정 세그먼트 원문을 이어 채점했다. 공통 단어 지연은 두 모델이 모두 맞힌 **54/91개**에 대해 단어의 주석상 끝부터 일치 본문 최초 발행까지 잰다. 갱신 간격은 새 문자나 숫자가 등장하면서 입력 끝점이 전진한 발행을 사용하고 발췌 양끝을 포함한다. 이번 집계는 Zipformer 120개 공백과 Qwen 13개 공백이다. 이 결과는 해당 구간의 관측이다. [Studio 단어 지연 구현](../../src/edge_asr/viewer/boundary_errors.py) · [최신 갱신 지표](../../src/edge_asr/viewer/continuity.py)

Qwen P8은 2026-11-27 RP5 파일럿의 CPU + Hailo-8L 실행(`1d4296a`)에서 가져왔다. Zipformer는 2026-12-11 RP5에 같은 692,544프레임을 독립 WAV로 공급했다(`a5577d0`, CPU 1.5GHz 상한·80ms 공급·Kiwi 0.28 운영 설정). 발췌의 float32 PCM SHA-256을 두 경로에서 대조했다. Qwen에는 원래 파일럿의 선행 요청 및 열 상태가 반영된다. 발췌 바로 앞 구간의 Qwen 확정이 발췌 시작 5.433초 뒤에 기록됐다. Zipformer의 마지막 확정에는 독립 입력의 EOF가 적용된다. 두 수치는 실행 조건 전체의 관측이다. 새 보드 실행은 보존된 main 소스와 운영 환경에서 수행했고 회수한 입력·실행 기록은 상대 경로별 SHA-256을 보드와 대조했다. [Qwen 보드 조건](../../results/summaries/asr-rp5-model-comparison-20261127.md) · [Zipformer 운영 구성](zipformer.md#b8-운영-실행)

## 영상 재현

Python 3.11 이상, Pillow 11.3.0, Node.js, Fontconfig와 Noto Sans CJK KR, PNG 입력과 `libx264`·AAC를 지원하는 FFmpeg가 필요하다. 기존 파일럿 WAV, 배포 TextGrid, 파일럿 manifest와 Qwen·Zipformer 기록을 로컬 경로에 준비한다. 다른 위치의 기록은 `--qwen-run`과 `--zipformer-run`으로 지정할 수 있다. 처음에는 앞의 두 명령으로 별도의 렌더링 환경을 만들고, 준비된 환경에서는 마지막 명령을 실행한다.

```bash
uv venv --python .venv/bin/python results/presentation/.venv-render
uv pip install --python results/presentation/.venv-render/bin/python Pillow==11.3.0

results/presentation/.venv-render/bin/python scripts/render_research_demo.py \
  --output results/presentation/research-demo-s27-reproduction-01
```

RP5 입력 자체를 다시 준비하려면 렌더러에 `--prepare-input results/presentation/research-demo-s27-reproduction-01/inputs`를 지정한다. 그 폴더를 RP5 저장소 아래 같은 상대 경로로 전달한 뒤 [V1.3 운영 명령](zipformer.md#b8-운영-실행)의 입력 manifest로 지정한다. `--gap-s 0`으로 실행하고 새 실행 경로를 사용한다. 회수한 실행 디렉터리는 렌더러의 `--zipformer-run`에 전달한다.

발행 시각은 Qwen은 원 파일럿 좌표에서 발췌 시작을 빼고, Zipformer는 독립 WAV의 시계를 사용한다. 원전사와 Kiwi sidecar를 읽고 Studio의 `captionPresentation`·`continuousCaption`으로 표시 상태를 계산한다. Ground Truth는 `pWord.ortho.`의 실제 단어 시작마다 본문 뒤에 추가된다. 세 번째 줄이 생기면 가장 오래된 한 줄이 화면 밖으로 올라간다. `timeline.json`에는 해당 시점의 본문을 전부 남긴다. 60fps 영상은 발행 이후 첫 프레임에 바뀌며 한 프레임에 여러 이벤트가 들어오면 그 시각의 최종 상태가 보인다.

| 파일 | 길이 |
| --- | ---: |
| `A-qwen-p8-vs-zipformer-v1.3.mp4` | 52.150초 |
| `B-zipformer-v1.3.mp4` | 49.333초 |

결과는 `results/presentation/research-demo-s27-20261211-01/videos-two-lines/`에 있다. `metrics.json`에 입력·기록·영상 해시와 지표, `timeline.json`에 원 발행 시각과 화면 상태가 있다. MP4는 1920×1080, 60fps, H.264 `avc1`·`yuv420p`, AAC-LC 48kHz로 인코딩한다. 같은 음원의 이전 편집본은 `results/presentation/research-demo-s27-20261211-01/videos-final/`, 여행 발췌본은 `results/presentation/research-demo-20261211-03/`에 보관한다. [PowerPoint 권장 형식](https://support.microsoft.com/en-us/powerpoint/video-and-audio-file-formats-supported-in-powerpoint)

## 검증

Ground Truth의 91개 단어가 주석 시각 순서로 누적되는지 확인했다. 두 모델의 표시 상태는 원 발행 로그에 대조했고, 인코딩된 자막 변경 전후와 요약 화면에서 A 754프레임, B 434프레임을 확인했다. 재생 프레임의 각 자막 영역에서 세 번째 줄이 비어 있음을 검사했다. 축소 화면에서 모델 배치, 한글, 누적 자막의 스크롤과 줄 간격을 검토했다. 12개 음성 시간창 모두 AAC 디코딩본과 원음의 최대 상관점이 0샘플 이동에서 나타났다. 두 파일은 0초에서 영상과 음성을 시작하고 요약 화면은 300프레임이다.

Host Chrome에서 두 파일을 1배속으로 마지막 프레임까지 재생했고 두 파일 모두 브라우저 집계 드롭은 0프레임이었다. `browser-playback.json`, `verification-A.json`, `verification-B.json`에 결과를 보존했다. Host Python 회귀 555개 중 551개 통과·선택 native 검사 4개 생략, Studio Node 검사 16개와 Ruff를 통과했다. Microsoft PowerPoint 앱과 물리 프로젝터는 검증 범위에 포함되지 않았다.

## 이용 범위

음원과 주석의 출처는 Seoul Corpus, Yun et al. (2015), *The Korean Corpus of Spontaneous Speech*, OpenSLR 113이다. 영상 끝에 CC BY-NC 2.0, 원음 발췌와 자막 합성을 표기했다. 프로젝트에서 확인한 이용 목적은 개인·학술 비상업 연구다. MP4와 원음·전사 로그는 Git에서 제외된 로컬 자산으로 보관한다. [OpenSLR 원 배포](https://www.openslr.org/113/) · [CC BY-NC 2.0](https://creativecommons.org/licenses/by-nc/2.0/)
