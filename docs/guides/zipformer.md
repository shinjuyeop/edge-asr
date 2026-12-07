# 한국어 Zipformer CPU 실행 기준

RP5의 주력 경로는 한국어 Zipformer 174M, INT8 ONNX, sherpa-onnx의 상태 유지형 CPU 전사입니다. 게시명은 174M이며 모델 카드의 실제 규모는 약 155.7M입니다. B0는 Greedy Search, 320ms 모델 전진, 100ms PCM 공급, 모델 2스레드, 1.2초 trailing-blank endpoint입니다. 인식기 스트림이 encoder cache를 유지하며 긴 입력을 동일 상태로 처리합니다. WAV 끝에 0.64초의 모델용 padding을 공급한 뒤 EOF를 배출합니다. RP5 비교의 CPU 상한은 1.5GHz입니다. [B0 모델 설정](../../configs/zipformer/b0.toml) · [시스템 구조](../reference/architecture.md)

## 모델과 환경

- 모델 리비전은 `f0e73b1653c3ea75898c6d949dd71c690c9121da`입니다. `chunk-16-left-128` encoder·decoder·joiner INT8 및 `tokens.txt`를 설정의 모델 디렉터리에 둡니다. [게시 자산](https://huggingface.co/kangkyu/icefall-asr-ko-streaming-zipformer-174m/tree/f0e73b1653c3ea75898c6d949dd71c690c9121da)
- 환경은 RP5 8GB ARM64, 프로젝트 `.venv` Python 3.11.18, sherpa-onnx/core 2.0.1과 내장 ONNX Runtime 1.28.2입니다. CPU 제공자로 실행하며 Hailo-8L 호출은 없습니다. [장비와 패키지](../reference/environment.md)
- 이전 동등 구성은 `configs/model_comparison/zipformer_174m_320ms.toml`에서 기본 Greedy를 사용했습니다. 당시 추론 소스는 `4486b7e`, 실측 원시는 RP5 `results/optimization/asr-comparison-20261127-01/`의 `replay-fixed100-zipformer_174m_320ms`, `replay-seoul8-zipformer_174m_320ms`, `replay-reading4-zipformer_174m_320ms`, `replay-independent-zipformer_174m_320ms`, `replay-stress-zipformer_174m_320ms`입니다. 개발 PC는 같은 실험 경로의 `rp5/`에 해시 대조본을 보관합니다. [B0 근거 실측](../../results/summaries/asr-rp5-model-comparison-20261127.md)

| 가중치 | SHA-256 |
| --- | --- |
| encoder INT8 | `e595e2e37f46078387868ffa656b775de787fa511cf851cf8e1892d7dbdabe54` |
| decoder INT8 | `f5dfa6c8609b29da86c739d4904889475c33b62e28e70c619952a0ee6c31416f` |
| joiner INT8 | `64efd9aeb71fb2278c713b3d5eb5ec45edf6b2ccd8716d3709044f17723c13fd` |
| tokens.txt | `435dfb9e0a2b6a79124f1a4d8f0f33a951b25384726e2e0d854f081533e6ec9d` |

후속 최적화에는 E0 데이터셋과 평가 절차를 적용합니다. RP5의 선택형 A3n 실행은 B4-H0 프로필을 사용합니다. [E0 평가](zipformer-e0.md) · [B4-H0 실행](zipformer-b4.md)

## 대표 실행

검증용 RP5에서 CPU 상한을 1.5GHz로 관리하고 기존 열 보호를 적용합니다. `manifest`에는 16kHz 모노 PCM·정답·순서를 고정한 JSONL을, `run`에는 새 출력 경로를 지정합니다. 기존 실측의 고정 100개·서울·낭독·Common Voice는 파일마다 2초 영점을 공급했습니다. 30분 명세는 WAV 자체에 간격이 들어 있으므로 `--gap-s 0`, `--timeout-s 2100`을 사용합니다. [RP5 실행·회수 절차](deployment.md)

```bash
.venv/bin/python scripts/edge_asr.py tools thermal-run \
  --output "$run" --timeout-s 1300 --temperature-policy operational -- \
  .venv/bin/python scripts/edge_asr.py tools replay-asr \
  --config configs/zipformer/b0.toml --manifest "$manifest" --output "$run" \
  --gap-s 2 --warmup-max-s 2.5
```

청취 서버에는 [B0 청취 프로필](../../configs/listener_zipformer_b0.toml)을 `tools listen-asr --port 8765 --profile configs/listener_zipformer_b0.toml`로 전달합니다. 서버 준비 시 기존 기준선의 고정 100개 명세와 음원을 확보합니다. [SSH 터널과 포트 8765](listener.md)

## B0 실측과 후속 검증

| 1배속 측정 | B0 |
| --- | ---: |
| 고정 100 CER / 첫 본문 p95 / 끝→확정 p95 | 9.80% / 3.36초 / 1.34초 |
| 서울 8 CER / 공통 주석 단어 표시 p95 / 전체 갱신 p95 | 8.17% / 0.89초 / 1.00초 |
| 연속 낭독 4 CER | 7.24% |
| Common Voice 24 CER | 12.58% |
| 30분 28초 CPU / 최고 온도 / decode step p95 | 18.6% / 79.3°C / 68.14ms |
| 30분 28초 드롭·실패·확정 유실 | 0·0·0 |

B1은 같은 가중치에서 Modified Beam Search의 최대 활성 경로 2·4·8을 비교했습니다. 경로 8은 고정 100개와 새 독립 표본의 CER를 낮췄고 30분의 탐색 비용과 부분 철회가 늘었습니다. 당시 B0를 운영 기준으로 유지했습니다. B2에서 빈 가설 철회와 장문·320ms CPU 계측을 마쳤습니다. B3의 A3n은 전체 subsampling과 상태 처리를 Hailo-8L에서 실행합니다. [B3 예비 평가](../../results/summaries/zipformer-b3-20261130.md) · [B1 실측](../../results/summaries/zipformer-b1-20261127.md) · [B2~B8 로드맵](../research/zipformer-hailo.md)

B5-1의 `--input-gain fixed12`와 `--input-gain rms24`는 Zipformer WAV 재생에서만 쓰는 선택형 실험이다. 설정을 생략하면 B0의 원본 PCM을 공급한다. B5-1의 `b0-blank025.toml`은 이득과 별개인 탐색 대조다. [B5-1 재현](../../experiments/zipformer_b5_1/README.md) · [실측과 운영 판정](../../results/summaries/zipformer-b5-1-20261201.md)

B5-2의 CPU Greedy `blank_penalty=0.25`는 [원래 ORT 설정](../../experiments/zipformer_b5_1/b0-blank025.toml)으로 재현합니다. B1-C Beam 8은 정확도 대조로 보존합니다. [B5-2 재현](../../experiments/zipformer_b5_2/README.md) · [실측](../../results/summaries/zipformer-b5-2-20261201.md)

## B6-B CPU Efficient

위 재생 명령의 `--config`에 [CPU Efficient](../../configs/zipformer/cpu-efficient.toml)를 지정하면 2스레드·Greedy 0에서 ORT intra-op 워커 스핀을 끕니다. [Greedy 0.25판](../../configs/zipformer/cpu-efficient-blank025.toml)은 같은 CPU 옵션에 B5-2 탐색을 적용합니다. 상대 CPU 옵션 경로는 저장소 루트에 기준을 둡니다. B6-B는 1.5GHz와 2.4GHz에 걸쳐 이 설정을 검증했습니다. [B6-B 실측](../../results/summaries/zipformer-b6b-20261201.md) · [재현 명령](../../experiments/zipformer_b6b/README.md)

## B8 운영 실행

현재 배포는 **Edge ASR V1.3**입니다. 아래의 ASR과 표시 설정은 [V1.3 운영 프로필](../../configs/listener_zipformer_b14.toml)로 [8765 Studio](listener.md)에서 실행합니다.

CPU Efficient Greedy 0.25와 1.5GHz 상한으로 WAV를 실제 1배속 처리합니다. `manifest`에는 음원과 순서가 있는 JSONL을, `run`에는 새 결과 경로를 지정합니다. 후처리 런타임은 별도 경로에 준비합니다. 클럭 가드는 종료 시 실행 전 상한과 governor를 복원합니다. [Kiwi 런타임 준비](../../experiments/zipformer_b7/README.md) · [B8 CPU 설정·상한](../../configs/zipformer/b8-validation.toml) · [청취 메뉴](listener.md)

```bash
B5_CPU_MAX_KHZ=1500000 bash experiments/zipformer_b5_1/run.sh guarded \
  .venv/bin/python scripts/edge_asr.py tools thermal-run \
  --output "$run" --timeout-s 2100 --temperature-policy operational -- \
  .venv/bin/python scripts/edge_asr.py tools replay-asr \
  --config configs/zipformer/cpu-efficient-blank025.toml --manifest "$manifest" --output "$run" \
  --gap-s 2 --warmup-max-s 2.5 \
  --warmup-manifest data/evaluation/zipformer-e0-20261130-01/pilot.jsonl \
  --caption-runtime runtimes/zipformer-caption-kiwi-0.25/python \
  --input-chunk-ms 80 --native-result-on-decode \
  --caption-partial 0.28 --compact-caption-log --compact-decoder-log
```

V1.1 대조는 [기존 운영 프로필](../../configs/listener_zipformer_cpu_efficient_blank025.toml)의 100ms 공급·Kiwi 0.5초를 사용합니다. 확정 전용 S0는 [Studio 확정 전용 프로필](../../configs/listener_zipformer_final_spacing.toml)을 선택합니다. 장시간 검증의 `stress` 명세는 내장 무음을 포함하므로 `--gap-s 0`으로 실행합니다. [B14 실측](../../results/summaries/zipformer-b14-20261204.md) · [B8 평가 절차](../../experiments/zipformer_b8/README.md)
