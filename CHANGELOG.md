# 변경 이력

## 1.3.1 공개 이후 · main

- 첫 설치에서 모델을 최대 1MiB씩 임시 파일에 기록하고 SHA-256을 확인합니다. 전송이 끊겨 다시 시도할 때는 처음부터 받습니다.
- Studio는 같은 입력 목록을 한 번만 읽습니다. 별도 워밍업 목록이 없는 WAV 실행은 준비한 첫 원음에서 워밍업 구간을 가져옵니다.
- 브라우저와 USB 마이크의 시간 기준을 실행 기록에서 구분했습니다. 마이크 정답이 하이픈으로 시작해도 원문으로 전달합니다.
- [직접 연결한 USB 마이크 실측](results/summaries/zipformer-usb-mic-20261210.md)과 [개발 문서](docs/README.md)를 갱신했습니다. V1.3 모델과 자막 정책은 유지합니다.

### 라이선스

프로젝트 자체 코드와 관련 문서의 라이선스를 MIT에서 [MIT-0](LICENSE)로 변경했습니다. 기존 공개 버전까지 저작권 표시와 허가문 첨부 의무를 없앴습니다. [외부 자료별 이용 조건](THIRD_PARTY.md)은 유지합니다.

## 1.3.1 · 설치와 인수인계

- [설치](docs/guides/setup.md) 시 전용 가상환경을 만들고 고정된 한국어 모델과 예제 WAV를 내려받아 SHA-256을 확인합니다. 일치하는 기존 파일은 재사용하고 충돌한 원본은 보존합니다.
- [첫 실행 목록](configs/zipformer/quickstart.toml)에서 과거 실험 자료 없이 공식 예제, RP5 USB 마이크와 브라우저 마이크를 선택할 수 있습니다.
- `bash start.sh --check`로 설치 상태를 확인합니다. `bash start.sh --check-rp5`는 실제 보드가 있어야 통과합니다. 두 명령 모두 서버를 열거나 CPU 상한을 변경하지 않습니다.
- CLI와 Python 배포물의 버전을 [한 곳](src/edge_asr/__init__.py)에서 관리합니다. 기존 설치의 메타데이터는 재설치 전까지 이전 번호일 수 있습니다.
- [인수인계 체크리스트](docs/guides/deployment.md#인수인계-체크리스트), [코드와 외부 자료의 이용 조건](THIRD_PARTY.md), [검증 범위](docs/status.md#새-장비-설치-검증)를 정리했습니다.

운영 모델·디코딩·자막 정책은 V1.3과 같습니다. 기존 RP5의 별도 clone에서 Python 3.13.5로 설치하고 공식 WAV와 디지털 마이크 입력의 1배속 실행을 확인했습니다. [실측 결과와 범위](results/summaries/studio-1.3.1-rp5-20261216.md)

## V1.3 · 기존 운영 기준

[복구 태그 edge-asr-v1.3](https://github.com/shinjuyeop/edge-asr/tree/edge-asr-v1.3)은 [B19 운영 검증](results/summaries/zipformer-b19-20261207.md)의 복구 기준입니다. 새 설치 스크립트가 도입되기 전의 소스입니다. 과거 실험의 커밋과 환경 표기는 당시 기록을 유지합니다.
