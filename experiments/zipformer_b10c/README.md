# B10-C ARM64 INT8 연산 진단

배포 모델과 런타임을 유지한 상태에서 작은 연산의 개선 후보를 검증한다. RP5 ORT 1.28.2에서 저장한 B10-A V1 그래프와 B10-B의 실제 MatMul 노드·차원을 사용한다. 소스 그래프의 해시와 별도 빌드 경로를 보존한다.

- `graphs.py`는 실제 INT8 가중치 여덟 개와 Stack 4 SwooshL의 비교 그래프를 만든다. 별도 Encoder에서는 지정한 활성만 추가 출력한다.
- `features.py`는 E0 일반·저음량·자연발화·12초 무음 이후 재개 원음의 45프레임 Fbank 창을 만든다. `capture.cc`가 RP5 배포 ORT에서 116개 상태를 이어받으며 실제 활성값을 기록한다.
- `bench.cc`는 같은 활성과 가중치에서 stock과 후보의 전체 ORT 호출을 교차 비교한다. 입력 설치·세션 로딩은 호출 시간 밖에 있다. 같은 가중치 반복과 여덟 가중치 교대 접근을 별도 집계한다.
- `kernels.cc`는 두 행에 공유되는 32채널 weight tile을 패킹하며, 두 activation 행을 같은 NEON `SDOT` 루프에서 처리한다. 정수 보정은 UINT8의 signed 표현을 복원한다. 양자화와 함께 4바이트씩 두 행을 교차 패킹한다. 양자화, 정수 결과, FP32 출력은 배포 ORT와 각각 대조한다. `swoosh.cc`의 융합 경로는 오버플로 분기를 유지하고 FP 결과를 별도로 검증한다.

빌드에는 ORT 1.28.2 헤더와 Eigen을 사용한다. ARM 빌드에서는 `-mcpu=cortex-a76 -ffp-contract=off`를 지정한다. 기본 패키지 설치 경로는 그대로 두고 별도 실험 산출물만 RP5에 동기화한다.

`encoder.py`는 실제 trace에서 한 가지 차원으로 관측된 노드와, 독립 검증한 네 가지 M/N/K를 대조한다. 스칼라 scale, INT8 weight zero point 0, 상수 bias가 일치하는 노드만 교체한다. shape나 가중치 이외의 조건이 지켜지지 않으면 그대로 ORT 연산자를 유지한다. 교체한 노드에 다른 활성 shape 또는 유한 범위를 벗어난 입력이 도착하면 같은 ORT의 DynamicQuantizeMatMul을 호출한다.

`run-encoder.sh`의 `screen`은 116개 cache와 Encoder 출력 및 L0 음향 좌표·토큰을 먼저 대조한다. 그다음 1·3·5초의 반복 고속 실행을 수집한다. `studio`는 같은 표기·저음량 자료로 S1과 접두부 로그를 고정한 1배속 대조를 만든다. `run-pmu.sh`의 24초 V1 실행은 별도 계측이며 순수 Encoder·자막 표시 지연과 직접 비교하지 않는다.
