# B7 · Zipformer 확정 자막 가독성

`--caption-runtime`을 지정한 Zipformer WAV 1배속은 Kiwi 0.25.1과 모델 0.25.0으로 성공한 확정 본문만 처리합니다. 작업 큐는 최대 2개, 입력은 512자 이하, 표시 기한은 원시 확정 뒤 200ms입니다. 원전사와 부분 발행은 기존 `jobs.jsonl`에 남고, 엔진 상태와 정규화 CER는 원전사를 따릅니다. 별도 `captions.jsonl`의 시간은 후처리 결과의 발행 시각입니다. 설치·초기화 실패, 기한 초과, 긴 구간은 원본으로 표시합니다.

Kiwi는 ARM64 휠과 모델을 프로젝트의 별도 경로 `runtimes/zipformer-caption-kiwi-0.25/python/`에 풀어 사용합니다. 기존 가상환경의 NumPy와 별도 `tqdm==4.67.1`을 사용합니다. Host에는 같은 버전의 x86-64 휠을 사용합니다. 보존한 ARM 배포 파일은 설치 전에 아래와 같이 확인할 수 있습니다. 새 장비에 모델 sdist를 직접 준비할 때는 결과 JSON의 게시 SHA-256을 대조한 뒤 `pip wheel --no-deps`로 플랫폼 독립 휠을 만듭니다. 설치한 `cong.mdl`은 B8 동결 설정의 모델 해시와 일치해야 합니다. [Kiwi 0.25.1](https://pypi.org/project/kiwipiepy/0.25.1/) · [모델 0.25.0](https://pypi.org/project/kiwipiepy-model/0.25.0/) · [배포 파일 SHA-256](../../results/summaries/zipformer-b7-20261201.json)

```bash
wheels=results/optimization/zipformer-b7-20261201-01/wheels
(cd "$wheels" && sha256sum -c arm64.sha256)
.venv/bin/python -m pip install --no-index --no-deps \
  --target runtimes/zipformer-caption-kiwi-0.25/python \
  "$wheels"/kiwipiepy-0.25.1-*aarch64.whl \
  "$wheels/kiwipiepy_model-0.25.0-py3-none-any.whl" \
  "$wheels/tqdm-4.67.1-py3-none-any.whl"
```

저장 텍스트 대조는 Host에서 합니다. 아래 명령은 오프라인 지표만 출력합니다.

```bash
PYTHONPATH=src .venv/bin/python -B -m experiments.zipformer_b7.evaluate \
  --runtime runtimes/zipformer-caption-kiwi-0.25/host \
  results/optimization/zipformer-b4-20261130-01/rp5/text-b0-fast
```

RP5 통합 대조는 기존 PCM과 CPU 가드로 실행합니다.

```bash
export B8_OUT=results/optimization/zipformer-b7-reproduce-01
bash experiments/zipformer_b8/run.sh 1500000 0.25 raw paced paired control
bash experiments/zipformer_b8/run.sh 1500000 0.25 kiwi paced paired candidate
```
