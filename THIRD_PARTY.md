# 코드와 외부 자료의 이용 조건

## 프로젝트 코드

Edge ASR에서 직접 작성한 코드와 관련 문서는 [MIT-0 라이선스](LICENSE)로 사용할 수 있습니다. 기존에 공개한 버전의 자체 코드와 관련 문서도 포함합니다. 누구나 개인·연구·상업 목적으로 사용하고 수정하거나 다른 제품에 포함해 재배포·판매할 수 있습니다. 저작권 표시, 출처 표기, 라이선스 사본 첨부, 수정한 소스 공개 의무가 없습니다. [MIT-0 표준 원문](https://spdx.org/licenses/MIT-0.html)

외부에서 가져온 코드와 모델, 음원, 데이터셋에는 각 배포처의 조건과 기존 고지가 적용됩니다. 아래 목록에서 출처를 확인하세요.

## 첫 설치에서 가져오는 자료

[설치 스크립트](install.sh)가 [고정 패키지](pyproject.toml)와 [모델·샘플](src/edge_asr/tools/data/studio_setup.py)을 각 배포처에서 받습니다. Git에는 가중치, WAV, Python 환경이 들어 있지 않습니다.

| 대상 | 출처와 버전 | 확인한 표기 |
| --- | --- | --- |
| 한국어 Zipformer 174M | [kangkyu 모델 리비전 f0e73b1](https://huggingface.co/kangkyu/icefall-asr-ko-streaming-zipformer-174m/tree/f0e73b1653c3ea75898c6d949dd71c690c9121da) · 320ms INT8 ONNX 3개, 토큰 | [모델 카드](https://huggingface.co/kangkyu/icefall-asr-ko-streaming-zipformer-174m)에 Apache-2.0 표기. 학습 데이터의 조건은 별도 확인 |
| 첫 실행 예제 | [k2-fsa 모델의 test_wavs](https://huggingface.co/k2-fsa/sherpa-onnx-streaming-zipformer-korean-2024-06-16/tree/ba6078bca4daf3f0dd37f79d0ab505af71df14a6/test_wavs) · `0.wav`와 전사 | [모델 카드](https://huggingface.co/k2-fsa/sherpa-onnx-streaming-zipformer-korean-2024-06-16)에 Apache-2.0 표기. 음성 파일 자체의 별도 재배포 허용 범위는 미확인 |
| 추론 | [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) 및 core 2.0.1 | Apache-2.0. 내장 [ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) 등 구성 요소의 고지도 확인 |
| 한국어 띄어쓰기 | [kiwipiepy 0.25.1](https://pypi.org/project/kiwipiepy/0.25.1/) · [kiwipiepy-model 0.25.0](https://pypi.org/project/kiwipiepy-model/0.25.0/) | 두 배포물은 Apache-2.0. 각 패키지의 LICENSE.txt와 NOTICE 참조 |
| 보조 패키지 | [NumPy 2.4.6](https://pypi.org/project/numpy/2.4.6/) · [tqdm 4.67.1](https://pypi.org/project/tqdm/4.67.1/) | NumPy는 BSD-3-Clause 외 구성 요소별 조건, tqdm은 MPL-2.0 및 MIT. 설치한 배포물의 고지 확인 |

설치된 배포물의 파일과 고지는 `.venv-studio/bin/python -m pip show -f kiwipiepy kiwipiepy-model sherpa-onnx numpy tqdm`으로 찾습니다. 설치 환경이나 모델을 별도 묶음으로 배포할 때는 해당 버전의 고지와 조건을 다시 확인하세요.

## 저장소에 보존한 자료

- [FP16 내적](native/gguf/f16_dot.cpp)과 [Q8 GEMV](native/gguf/q8_gemv.cpp)는 ggml-org/llama.cpp의 `7d7f028`에서 파생했습니다. 각 파일의 원저작자 표기와 MIT 라이선스 전문을 유지합니다.
- [M1 참고 스크립트](experiments/m1_zipformer/reference/README.md)는 RP5에서 가져온 원본입니다. 실행 경로에서 사용하지 않습니다. [sherpa-onnx 예제](https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/online-decode-files.py)와 관련한 [Apache-2.0 원문](experiments/m1_zipformer/reference/Apache-2.0.txt)을 함께 보관합니다. 반입한 파일의 정확한 upstream 리비전은 미확인입니다.
- README의 [Studio 비교 화면](docs/guides/media/studio-comparison.png)은 기존 V1.3·V1.2 기록의 캡처입니다. 화면에 표시된 한국어 문장은 Conneau 외 연구진의 [FLEURS](https://huggingface.co/datasets/google/fleurs) `ko_kr` 표본 `1441445080190694850`의 전사입니다. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)에 따라 출처를 밝힙니다. 전사는 화면에 그대로 표시되며 인식기의 출력은 별도로 표시됩니다.
- [자막 미리보기](docs/guides/media/official-captions.gif)는 공식 예제의 Host 전사 이벤트를 재구성한 무음 GIF입니다. 한국어 표시에 [Noto Sans CJK KR](https://github.com/notofonts/noto-cjk)을 사용했습니다.
- [연구 발표 영상](docs/guides/research_demo.md)은 Yun 외 연구진의 [Seoul Corpus, OpenSLR 113](https://www.openslr.org/113/) 발췌를 사용합니다. 원 배포처 표기는 [CC BY-NC 2.0](https://creativecommons.org/licenses/by-nc/2.0/)입니다. 원음·영상·개인 녹음은 공개 저장소와 릴리스에서 제외합니다.

다른 연구 자료는 [데이터 안내](docs/guides/datasets.md)와 [실험별 보고서](results/summaries/README.md)를 확인하세요. 위 목록의 범위는 첫 설치와 명시된 보존 자료입니다.
