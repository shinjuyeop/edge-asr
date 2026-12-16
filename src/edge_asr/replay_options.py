"""WAV·마이크 연속 입력의 공통 CLI 옵션. Studio 프로필도 이 설정으로 검사한다."""

import argparse
from pathlib import Path

from edge_asr.adapters.input_gain import POLICIES as INPUT_GAIN_POLICIES
from edge_asr.audio_policy import VAD_POLICIES
from edge_asr.captions.incremental import POLICIES as SPACING_POLICIES
from edge_asr.qwen.realtime.continuous import POLICY_VERSIONS
from edge_asr.segmentation import SEGMENT_LIMITS_S

ZIPFORMER_INPUT_CHUNK_MS = (10, 20, 40, 80, 100)


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/gguf.toml"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--warmup-manifest", type=Path, help="워밍업에만 첫 원음을 사용할 별도 manifest"
    )
    parser.add_argument("--fast", action="store_true", help="Transducer WAV를 대기 없이 순차 공급")
    parser.add_argument("--caption-runtime", type=Path, help="Zipformer 확정 자막용 Kiwi 실행 경로")
    parser.add_argument(
        "--caption-partial",
        choices=tuple(SPACING_POLICIES),
        help="부분 자막 최근 문맥 띄어쓰기의 선택 실험 정책",
    )
    parser.add_argument(
        "--compact-caption-log", action="store_true", help="부분 표시의 공통 접두부를 재사용해 기록"
    )
    parser.add_argument(
        "--compact-decoder-log", action="store_true", help="공급 로그의 동일한 직전 전사를 참조"
    )
    parser.add_argument(
        "--trace-native", action="store_true", help="변경·endpoint·EOF의 native 토큰 기록"
    )
    parser.add_argument(
        "--native-result-on-decode", action="store_true", help="Decode 뒤에만 native 가설 조회"
    )
    parser.add_argument(
        "--trace-transducer-stages", action="store_true", help="Zipformer WAV 결과 조회와 발행 계측"
    )
    parser.add_argument(
        "--input-gain", choices=tuple(INPUT_GAIN_POLICIES), help="실험용 인과적 Zipformer 입력 이득"
    )
    parser.add_argument(
        "--trace-input-gain", action="store_true", help="이득 창별 입력 RMS·피크·계수 기록"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-signal", type=Path, help="선택 청취 도구의 예약 시작 JSON")
    parser.add_argument(
        "--microphone-device", help="RP5 ALSA 입력 장치. 지정하면 manifest는 워밍업에만 사용"
    )
    parser.add_argument("--microphone-seconds", type=float, default=120)
    parser.add_argument("--browser-microphone-socket", type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--stop-signal", type=Path, help="마이크 입력만 정상 종료하고 최종 추론 배출"
    )
    parser.add_argument(
        "--reference", default="", help="마이크 전체 녹음의 선택 정답. 미입력 시 CER 미측정"
    )
    parser.add_argument(
        "--vad-model", type=Path, default=Path("models/silero-vad-k2-20261029/silero_vad.onnx")
    )
    parser.add_argument("--gap-s", type=float, default=1, choices=(0, 0.5, 1, 2))
    parser.add_argument(
        "--input-chunk-ms",
        type=int,
        default=100,
        choices=ZIPFORMER_INPUT_CHUNK_MS,
        help="Zipformer WAV PCM 공급 간격. 모델의 Encoder 전진 크기는 유지합니다.",
    )
    parser.add_argument(
        "--vad-preprocess",
        choices=tuple(VAD_POLICIES),
        default="identity",
        help="VAD 입력만 인과적 보정. ASR에는 identity 원음 유지",
    )
    parser.add_argument(
        "--vad-threshold",
        type=float,
        default=0.5,
        choices=(0.1, 0.2, 0.3, 0.5),
        help="VAD 시작 임계값 후보. 기본0.5 보존",
    )
    parser.add_argument(
        "--vad-max-speech-s",
        type=int,
        default=5,
        choices=(5, 15, 30),
        help="VAD가 판정을 강화하는 활성 길이. ASR 구간 상한과 독립; 기본5초 보존",
    )
    parser.add_argument(
        "--vad-short-span-s",
        type=float,
        default=argparse.SUPPRESS,
        help="지정 길이 이내에 시작한 쉼에서만 VAD 종료 대기를 200ms 연장",
    )
    parser.add_argument(
        "--vad-min-silence-s",
        type=float,
        default=argparse.SUPPRESS,
        help="일반 VAD 종료를 확정할 무음 길이. 기본 0.3초",
    )
    parser.add_argument(
        "--onset-context-s",
        type=float,
        default=argparse.SUPPRESS,
        help="발화 시작 앞에서 이전 구간이 소유하지 않은 PCM 최대 0.2초를 추가",
    )
    parser.add_argument(
        "--onset-context-max-gap-s",
        type=float,
        default=argparse.SUPPRESS,
        help="이전 VAD 소유 끝에서 현재 시작까지 이 시간 이내일 때만 시작 문맥 사용",
    )
    parser.add_argument(
        "--defer-provisional-punctuation",
        action="store_true",
        default=argparse.SUPPRESS,
        help="연속 청취 화면에서 생성 중인 끝 문장부호는 뒤 본문이나 확정이 도착할 때 표시",
    )
    parser.add_argument(
        "--boundary-end-grace-s",
        type=float,
        default=argparse.SUPPRESS,
        help="강제 절단 전 오른쪽의 확인된 PCM을 기다릴 시간. 음성이 이 안에서 끝나면 한 번에 확정",
    )
    parser.add_argument(
        "--boundary-pause-center",
        action="store_true",
        default=argparse.SUPPRESS,
        help="VAD 확률이 회복된 짧은 쉼 안에서 원음이 가장 조용한 위치를 경계로 사용",
    )
    parser.add_argument(
        "--boundary-acoustic",
        action="store_true",
        default=argparse.SUPPRESS,
        help="VAD 회복과 양쪽 원음 에너지가 뒷받침하는 쉼 내부에서만 분할",
    )
    parser.add_argument(
        "--boundary-repair",
        action="store_true",
        default=argparse.SUPPRESS,
        help="강제 경계만 다음 부분에 문맥을 빌려주고 제한 시간 내에 확정 어절을 대조",
    )
    parser.add_argument(
        "--warmup-max-s",
        type=float,
        default=argparse.SUPPRESS,
        help="구간 정책을 비교할 때 첫 원음에서 동일한 길이로 워밍업",
    )
    parser.add_argument(
        "--boundary-lookback-s",
        type=float,
        default=argparse.SUPPRESS,
        help="강제 상한 직전의 PCM을 보류하고 양측 음향을 비교해 분할점을 결정",
    )
    parser.add_argument(
        "--boundary-target-s",
        type=float,
        default=argparse.SUPPRESS,
        help="쉼 경계 탐색을 시작하는 소유 길이. --split-on-pause와 더 긴 --max-segment-s 사용",
    )
    parser.add_argument(
        "--boundary-energy-valley",
        action="store_true",
        default=argparse.SUPPRESS,
        help="VAD 쉼 외에 원음의 짧은 저에너지 구간 뒤 강세 회복도 분할 후보로 사용",
    )
    parser.add_argument(
        "--split-on-pause",
        action="store_true",
        default=argparse.SUPPRESS,
        help="상한 전 0.8초 안에서 짧은 쉼이 끝나면 발화 재개 지점에서 분할",
    )
    parser.add_argument(
        "--partial-after-s", type=float, default=2, choices=(0.45, 0.6, 0.8, 1, 2, 3)
    )
    parser.add_argument("--partial-interval-s", type=float, default=1, choices=(0.5, 1, 2, 4))
    parser.add_argument(
        "--partial-mode", choices=("fixed", "adaptive", "continuous"), default="fixed"
    )
    parser.add_argument("--partial-min-new-s", type=float, default=0.8)
    parser.add_argument("--partial-tail-margin-s", type=float, default=0.2)
    parser.add_argument("--adaptive-policy", choices=("recent", "budgeted"), default="recent")
    parser.add_argument(
        "--partial-cost-model",
        choices=("total", "audio", "audio_scaled"),
        default="total",
        help="budgeted 후속 비용 추정. audio는 음성 비용 확대만, audio_scaled는 축소도 적용",
    )
    parser.add_argument("--partial-budget-s", type=float, default=2.5)
    parser.add_argument(
        "--protect-short-followup",
        action="store_true",
        help="budgeted: 첫 성공 결과가4자 미만이면 후속1회의 비용 예산만 예외. 유휴/횟수/끝 여유 유지",
    )
    parser.add_argument("--partial-max-calls", type=int, default=2)
    parser.add_argument(
        "--continuous-policy",
        choices=tuple(POLICY_VERSIONS),
        default="latest",
        help="first_text_budget은 첫 본문을 우선하고 새 음성량·접두부 비용과 표시 공백으로 후속을 선별",
    )
    parser.add_argument(
        "--partial-after-display-s",
        type=float,
        default=argparse.SUPPRESS,
        help="같은 구간의 본문 부분 결과를 표시한 뒤 다음 부분 추론을 시작하기까지의 최소 시간",
    )
    parser.add_argument(
        "--first-snapshot-cap-s",
        type=float,
        default=argparse.SUPPRESS,
        help="첫 본문 정책의 지연된 첫 PCM 길이. 새 PCM 한 번 분량이 더 쌓였을 때 적용",
    )
    parser.add_argument(
        "--followup-gap-target-s",
        type=float,
        default=argparse.SUPPRESS,
        help="headroom_followup의 추가 요청을 생략했을 때 예상되는 표시 공백의 최소 초",
    )
    parser.add_argument(
        "--partial-thermal-policy",
        choices=("pause", "pace"),
        default="pause",
        help="continuous: pace는82~85°C/열 감속에 점진적 갱신 감속. 저전압·계측결측·예외고온 보류",
    )
    parser.add_argument(
        "--cancel-partial-for-final",
        action="store_true",
        help="continuous 선택: final 대기 시 실행 중 partial을 다음 토큰 경계에서 취소",
    )
    parser.add_argument(
        "--partial-followup-s",
        type=float,
        choices=(1, 2, 4),
        help="각 구간의 첫 부분 요청 뒤 한 번만 적용할 갱신 간격. 생략하면 기존 반복 간격 유지",
    )
    parser.add_argument("--max-segment-s", type=int, default=5, choices=SEGMENT_LIMITS_S)
    parser.add_argument("--drain-timeout-s", type=int, default=30, choices=(10, 30, 60))
    parser.add_argument("--queue-capacity", type=int, default=4, choices=(2, 4, 8))
    parser.add_argument(
        "--token-stream",
        action="store_true",
        help="별도 token_callback_v1 GGUF 빌드에서 생성 중 UTF-8 텍스트를 임시 표시",
    )
    parser.add_argument(
        "--no-partials",
        dest="partials",
        action="store_false",
        help="VAD/구간은 유지하고 부분 재전사만 끄는 대조",
    )
    parser.add_argument(
        "--silence-policy",
        choices=("preserve", "skip-zero"),
        default="skip-zero",
        help="완전0 PCM만 별도 기록하고 ASR 호출 생략. 조용한 음성 임계값 필터 아님",
    )
    return parser
