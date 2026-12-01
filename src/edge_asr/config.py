"""추론 라이브러리를 불러오지 않는 최소 TOML 설정 검사."""

import math
import tomllib
from pathlib import Path

from edge_asr.adapters import ONLINE_TRANSDUCERS, SUPPORTED_MODES

MODEL_FAMILIES = set(SUPPORTED_MODES)


def load_config(path: str | Path) -> dict:
    """실험 설정을 읽고 필수 항목을 검사한다. 자산 존재 여부는 검사하지 않는다."""
    with Path(path).open("rb") as handle:
        config = tomllib.load(handle)

    for section in ("model", "audio", "benchmark"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"[{section}] 테이블이 필요합니다.")

    if (
        not isinstance(config["model"].get("family"), str)
        or config["model"].get("family") not in MODEL_FAMILIES
    ):
        raise ValueError(f"model.family는 {sorted(MODEL_FAMILIES)} 중 하나여야 합니다.")
    for section, key in (("model", "path"), ("audio", "path")):
        value = config[section].get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{section}.{key}에 자산 경로를 지정하세요.")

    for section, key in (
        ("model", "num_threads"),
        ("audio", "sample_rate_hz"),
        ("audio", "chunk_ms"),
        ("benchmark", "warmup_runs"),
        ("benchmark", "repetitions"),
    ):
        value = config[section].get(key)
        minimum = 0 if key == "warmup_runs" else 1
        if type(value) is not int or value < minimum:
            raise ValueError(f"{section}.{key}는 {minimum} 이상의 정수여야 합니다.")

    if config["benchmark"].get("mode") not in {"batch", "paced_stream"}:
        raise ValueError("benchmark.mode는 batch 또는 paced_stream이어야 합니다.")
    return config


def load_evaluation_config(path: str | Path) -> dict:
    """공통 batch·paced_stream 평가. 기존 streaming_probe용 설정과 구분한다."""
    with Path(path).open("rb") as handle:
        supplied = tomllib.load(handle)
    if set(supplied) - {"model", "audio", "evaluation", "streaming"}:
        raise ValueError(
            "공통 평가 설정은 [model], [audio], [evaluation], [streaming]을 사용합니다."
        )
    for section in ("model", "audio", "evaluation"):
        if not isinstance(supplied.get(section), dict):
            raise ValueError(f"[{section}] 테이블이 필요합니다.")
    family = supplied["model"].get("family")
    if not isinstance(family, str) or family not in SUPPORTED_MODES:
        raise ValueError(f"아직 구현하지 않은 공통 평가 모델: {family}")
    mode = supplied["evaluation"].get("mode", "batch")
    if not isinstance(mode, str) or mode not in SUPPORTED_MODES[family]:
        raise ValueError(f"{family}의 지원 평가 모드는 {SUPPORTED_MODES[family]}입니다: {mode}")
    model_keys = {"family", "path", "num_threads", "tokens"}
    model_keys |= (
        {"encoder", "decoder", "joiner", "tail_padding_s", "endpoint_silence_s"}
        if family in ONLINE_TRANSDUCERS
        else {"model_file", "language", "use_itn", "quantization"}
    )
    if family == "nemotron":
        model_keys.add("language")
    if family == "zipformer":
        model_keys.update(
            ("decoding_method", "max_active_paths", "blank_penalty", "cpu_provider_config")
        )
    if family == "whisper":
        model_keys = {"family", "path", "num_threads", "tokens", "encoder", "decoder", "language"}
    if family in {"qwen3_asr", "qwen3_gguf"}:
        model_keys = {
            "family",
            "path",
            "num_threads",
            "language",
            "quantization",
            "max_total_len",
            "max_new_tokens",
        }
    if family == "qwen3_gguf":
        model_keys |= {
            "runtime_library",
            "runtime_manifest",
            "asset_manifest",
            "num_threads_batch",
            "cache_text_prefix",
            "audio_quantization",
            "conv_kernel_manifest",
            "audio_feature_cache_manifest",
            "audio_feature_cache_mode",
            "partial_audio_window_s",
            "partial_audio_window_ms",
            "partial_audio_window_cache",
            "final_token_draft_block",
            "prepare_final_audio",
        }
    allowed = {
        "model": model_keys,
        "audio": {"sample_rate_hz"},
        "evaluation": {"mode", "warmup_runs", "normalization", "output_dir"},
    }
    for section, keys in allowed.items():
        if set(supplied[section]) - keys:
            raise ValueError(f"알 수 없는 {section} 설정: {sorted(set(supplied[section]) - keys)}")
    model_defaults = (
        {"num_threads": 2, "tail_padding_s": 0.66}
        if family in ONLINE_TRANSDUCERS
        else {
            "num_threads": 1,
            "model_file": "model.int8.onnx",
            "tokens": "tokens.txt",
            "quantization": "int8",
        }
    )
    if family == "whisper":
        model_defaults = {
            "num_threads": 2,
            "encoder": "base-encoder.int8.onnx",
            "decoder": "base-decoder.int8.onnx",
            "tokens": "base-tokens.txt",
        }
    if family in {"qwen3_asr", "qwen3_gguf"}:
        model_defaults = {
            "num_threads": 1,
            "quantization": "int8",
            "max_total_len": 512,
            "max_new_tokens": 128,
        }
    if family == "qwen3_gguf":
        model_defaults["quantization"] = "q8_0"
    config = {
        "model": {**model_defaults, **supplied["model"]},
        "audio": {"sample_rate_hz": 16000, **supplied["audio"]},
        "evaluation": {
            "mode": "batch",
            "warmup_runs": 3,
            "normalization": "ko_cer_v1",
            "output_dir": "results/evaluations",
            **supplied["evaluation"],
        },
    }
    if not isinstance(config["model"].get("path"), str) or not config["model"]["path"].strip():
        raise ValueError("model.path가 필요합니다.")
    for section, key, minimum in (
        ("model", "num_threads", 1),
        ("audio", "sample_rate_hz", 1),
        ("evaluation", "warmup_runs", 0),
    ):
        value = config[section][key]
        if type(value) is not int or value < minimum:
            raise ValueError(f"{section}.{key}는 {minimum} 이상의 정수여야 합니다.")
    if "num_threads_batch" in config["model"]:
        value = config["model"]["num_threads_batch"]
        if type(value) is not int or value < 1:
            raise ValueError("model.num_threads_batch는 1 이상의 정수여야 합니다.")
    if (
        "cache_text_prefix" in config["model"]
        and type(config["model"]["cache_text_prefix"]) is not bool
    ):
        raise ValueError("model.cache_text_prefix는 true/false여야 합니다.")
    if type(config["model"].get("prepare_final_audio", False)) is not bool:
        raise ValueError("model.prepare_final_audio는 true/false여야 합니다.")
    if family in ONLINE_TRANSDUCERS:
        padding = config["model"]["tail_padding_s"]
        if (
            type(padding) not in (int, float)
            or not math.isfinite(padding)
            or not 0 <= padding <= 10
        ):
            raise ValueError("model.tail_padding_s는 0~10초의 유한한 수여야 합니다.")
        endpoint = config["model"].get("endpoint_silence_s")
        if endpoint is not None and (
            type(endpoint) not in (int, float)
            or not math.isfinite(endpoint)
            or not 0.2 <= endpoint <= 5
        ):
            raise ValueError("model.endpoint_silence_s는 0.2~5초의 유한한 수여야 합니다.")
        if family == "zipformer":
            provider_config = config["model"].get("cpu_provider_config")
            if provider_config is not None and (
                not isinstance(provider_config, str) or not provider_config.strip()
            ):
                raise ValueError("model.cpu_provider_config는 ORT CPU 옵션 파일 경로여야 합니다.")
            method = config["model"].get("decoding_method", "greedy_search")
            if method not in ("greedy_search", "modified_beam_search"):
                raise ValueError(
                    "model.decoding_method는 greedy_search 또는 modified_beam_search입니다."
                )
            paths = config["model"].get("max_active_paths")
            if method == "modified_beam_search" and (type(paths) is not int or paths < 1):
                raise ValueError(
                    "modified_beam_search에는 양의 정수 max_active_paths가 필요합니다."
                )
            if method == "greedy_search" and paths is not None:
                raise ValueError("max_active_paths는 modified_beam_search에서만 사용합니다.")
            penalty = config["model"].get("blank_penalty")
            if penalty is not None and (
                type(penalty) not in (int, float) or not math.isfinite(penalty) or penalty < 0
            ):
                raise ValueError("model.blank_penalty는 0 이상의 유한한 수여야 합니다.")
        if family == "nemotron" and (
            config["model"].get("language") != "ko"
            or config["audio"]["sample_rate_hz"] != 16000
            or any(key not in config["model"] for key in ("encoder", "decoder", "joiner"))
        ):
            raise ValueError("Nemotron에는 ko·16000Hz와 encoder/decoder/joiner 파일이 필요합니다.")
    elif family == "whisper":
        if config["model"].get("language") != "ko" or config["audio"]["sample_rate_hz"] != 16000:
            raise ValueError("Whisper 비교는 다국어 Base의 ko·16000Hz를 사용합니다.")
    elif family == "sensevoice":
        language = config["model"].get("language")
        if not isinstance(language, str) or language not in {"ko", "auto", "zh", "en", "ja", "yue"}:
            raise ValueError("SenseVoice model.language를 명시하세요: ko/auto/zh/en/ja/yue")
        if type(config["model"].get("use_itn")) is not bool:
            raise ValueError("SenseVoice model.use_itn을 true/false로 명시하세요.")
        if config["model"]["quantization"] != "int8":
            raise ValueError("현재 SenseVoice 어댑터는 배포 INT8 모델 설정을 사용합니다.")
        if config["audio"]["sample_rate_hz"] != 16000:
            raise ValueError("SenseVoice 입력은 16000Hz여야 합니다.")
    else:
        if config["model"].get("language") != "ko" or config["audio"]["sample_rate_hz"] != 16000:
            raise ValueError("현재 Qwen 평가는 한국어 ko·16000Hz를 사용합니다.")
        if family == "qwen3_gguf":
            from edge_asr.qwen.audio_windows import validate_audio_windows
            from edge_asr.qwen.gguf import QUANTIZATIONS
            from edge_asr.qwen.token_drafts import validate_token_drafts

            validate_audio_windows(config["model"])
            validate_token_drafts(config["model"])

            if config["model"]["quantization"] not in QUANTIZATIONS:
                raise ValueError(f"GGUF 양자화는 {QUANTIZATIONS}입니다.")
            audio_quant = config["model"].get("audio_quantization", "q8_0")
            if audio_quant not in ("q8_0", "q4_0"):
                raise ValueError("GGUF audio_quantization은 q8_0/q4_0입니다.")
            asset = config["model"].get("asset_manifest")
            feature_cache = config["model"].get("audio_feature_cache_manifest")
            if feature_cache is not None and (
                not isinstance(feature_cache, str) or not feature_cache.strip()
            ):
                raise ValueError("audio_feature_cache_manifest는 파일 경로여야 합니다.")
            if "audio_feature_cache_mode" in config["model"] and (
                not feature_cache
                or config["model"]["audio_feature_cache_mode"] not in ("off", "verify", "on")
            ):
                raise ValueError("음성 특징 캐시 manifest와 off/verify/on 모드가 필요합니다.")
            if "conv_kernel_manifest" in config["model"]:
                conv = config["model"]["conv_kernel_manifest"]
                if not isinstance(conv, str) or not conv.strip():
                    raise ValueError("conv_kernel_manifest는 파일 경로여야 합니다.")
            if asset is not None and (not isinstance(asset, str) or not asset.strip()):
                raise ValueError("asset_manifest는 파일 경로여야 합니다.")
            if (config["model"]["quantization"] != "q8_0" or audio_quant != "q8_0") and not asset:
                raise ValueError("새 GGUF 양자화에는 asset_manifest가 필요합니다.")
        elif config["model"]["quantization"] != "int8":
            raise ValueError("현재 ONNX Qwen 양자화는 int8입니다.")
        if family == "qwen3_gguf":
            for key in ("runtime_library", "runtime_manifest"):
                if (
                    not isinstance(config["model"].get(key), str)
                    or not config["model"][key].strip()
                ):
                    raise ValueError(f"model.{key} 경로가 필요합니다.")
        total, new = config["model"]["max_total_len"], config["model"]["max_new_tokens"]
        if type(total) is not int or total != 512:
            raise ValueError("현재 검증 Qwen KV 길이는 max_total_len=512입니다.")
        if type(new) is not int or not 1 <= new <= 256:
            raise ValueError("Qwen max_new_tokens는 1~256 정수여야 합니다.")
    for key in ("tokens", "encoder", "decoder", "joiner", "model_file"):
        if key in config["model"] and (
            not isinstance(config["model"][key], str) or not config["model"][key].strip()
        ):
            raise ValueError(f"model.{key}는 파일 경로 문자열이어야 합니다.")
    from edge_asr.metrics import NORMALIZATIONS

    if config["evaluation"]["mode"] == "paced_stream":
        streaming = supplied.get("streaming")
        if not isinstance(streaming, dict):
            raise ValueError("paced_stream에는 [streaming] 테이블이 필요합니다.")
        if set(streaming) - {"chunk_ms", "queue_capacity_chunks", "drop_policy", "drain_timeout_s"}:
            raise ValueError("알 수 없는 streaming 설정입니다.")
        streaming = {
            "chunk_ms": 100,
            "queue_capacity_chunks": 5,
            "drop_policy": "drop_newest",
            "drain_timeout_s": 10.0,
            **streaming,
        }
        for key, low, high in (("chunk_ms", 5, 1000), ("queue_capacity_chunks", 1, 1000)):
            value = streaming[key]
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"streaming.{key}는 {low}~{high} 정수여야 합니다.")
        timeout = streaming["drain_timeout_s"]
        if (
            type(timeout) not in (int, float)
            or not math.isfinite(timeout)
            or not 1 <= timeout <= 300
        ):
            raise ValueError("streaming.drain_timeout_s는 1~300초의 유한한 수여야 합니다.")
        if streaming["drop_policy"] != "drop_newest":
            raise ValueError("현재 큐 초과 정책은 drop_newest입니다.")
        if config["audio"]["sample_rate_hz"] * streaming["chunk_ms"] % 1000:
            raise ValueError("chunk_ms는 정수 프레임 수여야 합니다.")
        config["streaming"] = streaming
    elif "streaming" in supplied:
        raise ValueError("batch 모드에는 [streaming]을 지정하지 않습니다.")
    if (
        not isinstance(config["evaluation"]["normalization"], str)
        or config["evaluation"]["normalization"] not in NORMALIZATIONS
    ):
        raise ValueError("지원하지 않는 정규화 정책입니다.")
    if (
        not isinstance(config["evaluation"]["output_dir"], str)
        or not config["evaluation"]["output_dir"].strip()
    ):
        raise ValueError("evaluation.output_dir는 경로 문자열이어야 합니다.")
    return config
