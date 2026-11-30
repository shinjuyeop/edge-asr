# Zipformer B4 CPU·Hailo 비교 조건

B4-H0는 문장 앞부분 누락을 재현한 뒤 채택을 보류한 연구 프로필이다. 기본 운영은 B0를 사용한다. [B4 판정과 RP5 결과](../../results/summaries/zipformer-b4-20261130.md)

CPU B0와 B4-H0 후보는 320ms 청크, 100ms PCM, 2스레드, Greedy, 1.2초 trailing blank와 EOF padding을 공유한다. B4-H0는 B3의 183표본 A3n HEF를 호출해 특징과 embed cache를 교환한다. CPU는 Fbank, 나머지 115개 상태, 여섯 Encoder stack, Predictor, Joiner와 Search를 처리한다. [CPU 기준](zipformer.md) · [B4-H0 설정](../../configs/zipformer/b4-h0.toml) · [고정 실행 자산과 SHA-256](../../configs/zipformer/b4-h0.sha256)

## 실험 전 판정 기준

- L0의 고속·1배속에서 PCM 순서와 커버리지, 전사, native 토큰과 시간 좌표 및 endpoint·EOF 이벤트가 일치해야 한다.
- L3 합산 CER 증가는 0.5%p 이내, 각 데이터셋은 1.5%p 이내를 목표로 한다. 발화 대응 부트스트랩의 95% 구간과 신규 빈 전사, 이름·숫자·반복 및 장문 오류를 함께 본다. L2의 원본·−12dB에서 신규 빈 전사는 개별 원음을 확인한다.
- 같은 날 맞춘 1배속 대조에서 공통 단어 끝→표시와 발화 중 갱신 공백의 p95는 각각 0.10초 이내 악화를 허용하고, 매칭률을 함께 확인한다. 프로세스 CPU 시간과 청크 p95의 5% 감소를 개발 목표로 평가한다.
- L5에서 현재 열 제한, 장치 오류, 입력 드롭, 모델 실패, 확정 유실이 각각 0건이어야 한다. 무음 뒤 재개와 CPU 재시작 경로를 확인한다. L4는 최종 검증용으로 보존한다.

## RP5 선택 실행

저장소 루트에서 B3 실행 자산을 확보하고 `bash experiments/zipformer_b3/replay-h0.sh --check`로 해시와 장치 접근을 확인한다. `tools thermal-run`의 하위 명령으로 `bash experiments/zipformer_b3/replay-h0.sh --manifest "$manifest" --output "$run" --gap-s 2 --warmup-max-s 2.5`를 사용한다. 실제 비교의 CPU 상한은 1.5GHz다. [RP5 시험 절차](zipformer.md#대표-실행)

Hailo 오류가 발생한 세션은 실패 기록을 보존하고 종료한다. 새 스트림은 일반 실행기에서 `--config configs/zipformer/b0.toml`을 사용해 CPU로 시작한다. 녹음된 입력을 복구할 때는 원 PCM을 처음부터 다시 공급한다. 실시간 재시작에서는 저장하지 않은 음성과 중단 지점의 진행 상태를 복구할 수 없다.
