"""연속 Zipformer WAV의 선택형 float32 입력 이득."""

import hashlib
import math
import sys
import time
from array import array

from edge_asr.audio_policy import BLOCK_FRAMES, rms_dbfs
from edge_asr.metrics import distribution

POLICIES = {
    "fixed12": {"max_db": 12, "target_dbfs": None},
    "rms24": {"max_db": 24, "target_dbfs": -42},
    "speech_slew9": {
        "max_db": 9,
        "target_dbfs": -42,
        "min_dbfs": -75,
        "low_dbfs": -46,
        "min_lag_correlation": 0.35,
        "attack_db_per_window": 1.5,
        "release_db_per_window": 2.0,
    },
}
FLOOR_DBFS = -88
LOW_DBFS = -42
PEAK_LIMIT = 0.98
WINDOW = 320
RAMP = 80


class InputGain:
    def __init__(self, policy, trace=None):
        self.policy = policy
        self.settings = POLICIES[policy]
        self.trace = trace
        self.previous_gain = 1.0
        self.sha256 = hashlib.sha256()
        self.times = []
        self.frames = self.boosted_frames = self.limited_windows = self.clipped_samples = 0
        self.max_gain = 1.0
        self.output_peak = 0.0

    def process(self, samples):
        if not 0 < len(samples) <= BLOCK_FRAMES:
            raise ValueError("입력 이득은 100ms 이하 PCM 청크를 받습니다.")
        start = time.perf_counter()
        output = array("f")
        for offset in range(0, len(samples), WINDOW):
            block = samples[offset : offset + WINDOW]
            dbfs = rms_dbfs(block)
            peak = max(map(abs, block))
            limit = max(1.0, PEAK_LIMIT / peak) if peak else 1.0
            desired = 1.0
            if self.policy == "speech_slew9":
                settings = self.settings
                target = 0.0
                if dbfs is not None and settings["min_dbfs"] <= dbfs < settings["low_dbfs"]:
                    energy = sum(value * value for value in block)
                    lag = sum(a * b for a, b in zip(block, block[1:])) / energy
                    if lag >= settings["min_lag_correlation"]:
                        target = min(settings["max_db"], settings["target_dbfs"] - dbfs)
                if dbfs is not None and dbfs >= settings["min_dbfs"]:
                    previous_db = 20 * math.log10(self.previous_gain)
                    limited_db = max(previous_db - settings["release_db_per_window"], target)
                    desired = 10 ** (
                        min(previous_db + settings["attack_db_per_window"], limited_db) / 20
                    )
            elif dbfs is not None and FLOOR_DBFS <= dbfs < LOW_DBFS:
                target = self.settings["target_dbfs"]
                gain_db = (
                    self.settings["max_db"]
                    if target is None
                    else min(self.settings["max_db"], target - dbfs)
                )
                desired = 10 ** (gain_db / 20)
            gain = min(desired, limit)
            # 무음/바닥 잡음은 이전 증폭을 이어받지 않는다. 큰 피크는 현재 창에서 즉시 제한한다.
            before = (
                min(self.previous_gain, limit)
                if dbfs is not None and dbfs >= self.settings.get("min_dbfs", FLOOR_DBFS)
                else 1.0
            )
            self.limited_windows += limit < max(desired, self.previous_gain)
            if gain != before:
                ramp = min(len(block), RAMP)
                delta = (gain - before) / ramp
                output.extend(
                    value * (before + delta * (i + 1)) for i, value in enumerate(block[:ramp])
                )
                output.extend(value * gain for value in block[ramp:])
            elif gain > 1:
                output.extend(value * gain for value in block)
            else:
                output.extend(block)
            self.previous_gain = gain
            self.max_gain = max(self.max_gain, before, gain)
            if max(before, gain) > 1.0:
                self.boosted_frames += len(block) if gain > 1 else min(len(block), RAMP)
            if self.trace is not None:
                self.trace(
                    {
                        "start_frame": self.frames + offset,
                        "end_frame": self.frames + offset + len(block),
                        "input_rms_dbfs": dbfs,
                        "input_peak": peak,
                        "gain_from": before,
                        "gain_to": gain,
                        "peak_gain_limit": limit,
                    }
                )
        peak = max(map(abs, output))
        self.output_peak = max(peak, self.output_peak)
        if peak > 1:
            self.clipped_samples += sum(abs(x) > 1 for x in output)
        self.frames += len(output)
        self.times.append(time.perf_counter() - start)
        payload = output
        if sys.byteorder != "little":
            payload = array("f", output)
            payload.byteswap()
        self.sha256.update(payload.tobytes())
        return output

    def metadata(self):
        return {
            "policy": self.policy,
            "settings": {
                **self.settings,
                "floor_dbfs": FLOOR_DBFS,
                "low_dbfs": LOW_DBFS,
                "peak_limit": PEAK_LIMIT,
                "window_frames": WINDOW,
                "ramp_frames": RAMP,
            },
            "frames": self.frames,
            "float32_sha256": self.sha256.hexdigest(),
            "boosted_frames": self.boosted_frames,
            "peak_limited_windows": self.limited_windows,
            "clipped_samples": self.clipped_samples,
            "output_peak": self.output_peak,
            "max_linear_gain": self.max_gain,
            "chunk_wall_s": distribution(self.times),
            "total_wall_s": sum(self.times),
            "scope": "raw source frames only; warmup and EOF padding excluded",
        }
