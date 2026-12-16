"""Studio 프로필을 연속 입력 워커와 온도·클럭 제어 명령으로 변환한다."""

import os
import subprocess
import sys

from edge_asr.artifacts import digest
from edge_asr.replay import argument_parser


def replay_args(root, profile, output, manifest, *, gap_s=None, microphone=False):
    args = [
        "--config",
        str(root / profile["config"]),
        "--manifest",
        str(manifest),
        "--output",
        str(output),
        "--vad-model",
        str(root / profile["vad_model"]),
    ]
    options = dict(profile.get("replay", {}))
    if microphone:
        # 장치 수집은 stream/producer.jsonl에 실제 수집 프레임을 기록한다.
        options.pop("compact_decoder_log", None)
    if gap_s is not None:
        options["gap_s"] = gap_s
    for key, value in options.items():
        if key in (
            "output",
            "config",
            "manifest",
            "warmup_manifest",
            "start_signal",
            "vad_model",
            "stop_signal",
            "microphone_device",
            "browser_microphone_socket",
            "reference",
            "microphone_seconds",
        ):
            raise ValueError("replay 표에는 연속 입력 옵션만 지정합니다.")
        if key == "partials":
            if value is False:
                args.append("--no-partials")
        elif isinstance(value, bool):
            if value:
                args.append("--" + key.replace("_", "-"))
        else:
            args.extend(["--" + key.replace("_", "-"), str(value)])
    return args


def hailo_worker_prefix(root, profile):
    """선택한 로컬 프로필의 CNN 자산을 확인하고 추론 자식에만 넘긴다."""
    if "hailo" not in profile:
        return []
    if not os.access("/dev/hailo0", os.R_OK | os.W_OK):
        raise ValueError("Hailo 장치가 준비되지 않았습니다. RP5 장치 실행 명령을 확인하세요.")
    options = profile["hailo"]
    paths = {}
    for key in ("preload", "cnn_stack_hef"):
        path = root / options[key]
        if not path.is_file() or digest(path) != options[f"{key}_sha256"]:
            raise ValueError(f"Hailo {key} 자산 경로·해시를 확인하세요: {path}")
        paths[key] = path
    return [
        "env",
        f"LD_PRELOAD={paths['preload']}",
        f"EDGE_ASR_HAILO_CNN_STACK_HEF={paths['cnn_stack_hef']}",
        "EDGE_ASR_HAILO_TEMPERATURE=1",
    ]


def microphone_args(microphone, output, *, browser):
    from edge_asr.microphone import devices

    if not browser and microphone.get("device") not in {d["id"] for d in devices()}:
        raise ValueError("마이크 목록을 새로 확인해 장치를 선택하세요.")
    seconds, reference = microphone.get("seconds"), microphone.get("reference", "")
    if type(seconds) is not int or not 5 <= seconds <= 600:
        raise ValueError("마이크 입력 제한은 5~600초 정수입니다.")
    if not isinstance(reference, str) or len(reference) > 1000 or "\0" in reference:
        raise ValueError("정답은 1,000자 이하 문자열입니다.")
    return [
        "--microphone-device",
        "브라우저 마이크" if browser else microphone["device"],
        "--microphone-seconds",
        str(seconds),
        "--reference=" + reference.strip(),
        "--stop-signal",
        str(output / "viewer-finish.json"),
    ]


def worker_command(root, profile, args, *, microphone):
    """Hailo 전용 실행과 공통 CPU 실행의 인자 및 장치 조건을 확인한다."""
    argument_parser().parse_args(args)
    if profile.get("zipformer_hailo") and not os.access("/dev/hailo0", os.R_OK | os.W_OK):
        raise ValueError("Hailo 장치가 준비되지 않았습니다. 기존 기록을 선택하세요.")
    worker_prefix = hailo_worker_prefix(root, profile)
    script = str(root / "scripts/edge_asr.py")
    if profile.get("zipformer_hailo"):
        if profile["config"] != "configs/zipformer/b4-h0.toml" or microphone:
            raise ValueError("A3n 청취에는 고정 B4-H0 설정과 WAV 입력이 필요합니다.")
        launcher = ["bash", str(root / "experiments/zipformer_b3/replay-h0.sh")]
        check = subprocess.run([*launcher, "--check"], capture_output=True, text=True, timeout=30)
        if check.returncode:
            raise ValueError(check.stderr.strip() or "B4-H0 실행 자산을 확인하세요.")
        return [*launcher, *args[2:]]
    return [*worker_prefix, sys.executable, script, "tools", "replay-asr", *args]


def guarded_command(root, cache, output, profile, worker, *, microphone):
    cpu_cap = profile.get("cpu_max_khz")
    if cpu_cap is not None and (
        type(cpu_cap) is not int
        or cpu_cap not in {1500000, 1800000, 2100000, 2400000}
        or profile["config"]
        not in {
            "configs/zipformer/b12a-native-160-int8.toml",
            "configs/zipformer/cpu-efficient.toml",
            "configs/zipformer/cpu-efficient-blank025.toml",
        }
    ):
        raise ValueError("CPU 상한은 지원하는 Zipformer CPU 프로필에 적용합니다.")
    script = str(root / "scripts/edge_asr.py")
    guarded_mic = microphone and cpu_cap is not None
    command = [
        sys.executable,
        script,
        "tools",
        "thermal-run",
        "--output",
        str(output),
        "--timeout-s",
        "2100" if cpu_cap is not None and not guarded_mic else "1800",
        "--temperature-policy",
        "warn75-stop80" if guarded_mic else "operational",
        *([] if guarded_mic else ["--skip-temperature-admission"]),
        "--",
        *worker,
    ]
    if cpu_cap is not None:
        command = [
            "env",
            f"B5_CPU_MAX_KHZ={cpu_cap}",
            f"B5_OUT={cache}",
            "bash",
            str(root / "experiments/zipformer_b5_1/run.sh"),
            "guarded",
            *command,
        ]
    return command
