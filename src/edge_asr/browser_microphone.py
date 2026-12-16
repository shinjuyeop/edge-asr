"""Studio와 추론 워커 사이의 브라우저 PCM 전송."""

import math
import os
import socket
import struct
import time
from contextlib import contextmanager

from edge_asr.artifacts import read_json

FRAMES = 1280
WINDOW = 4
UPLOAD_HEADER = struct.Struct("!Id")
RELAY_HEADER = struct.Struct("!BIdd")
UPLOAD_MAX = UPLOAD_HEADER.size + FRAMES * 2
PCM, FINISH, ABORT = range(3)


def check_browser_stop(path):
    if path and path.exists():
        raise RuntimeError(read_json(path)["error"])


@contextmanager
def address(path):
    # Linux의 Unix 소켓 경로 길이 제한과 작업 디렉터리에 의존하지 않는다.
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        yield f"/proc/self/fd/{fd}/{path.name}"
    finally:
        os.close(fd)


def relay(path, kind, frame, captured_s, received_s, payload=b""):
    with address(path) as name, socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as tx:
        tx.setblocking(False)
        try:
            tx.sendto(RELAY_HEADER.pack(kind, frame, captured_s, received_s) + payload, name)
        except BlockingIOError:
            raise ValueError("RP5 입력 전송 큐가 가득 찼습니다.") from None
        except (ConnectionRefusedError, FileNotFoundError):
            raise ValueError("RP5 브라우저 입력이 종료됐습니다.") from None


def unpack_upload(packet):
    if not UPLOAD_HEADER.size + 2 <= len(packet) <= UPLOAD_MAX:
        raise ValueError("마이크 PCM 블록 크기가 올바르지 않습니다.")
    frame, captured_s = UPLOAD_HEADER.unpack_from(packet)
    pcm = packet[UPLOAD_HEADER.size :]
    if frame % FRAMES or len(pcm) % 2 or not math.isfinite(captured_s) or captured_s < 0:
        raise ValueError("마이크 프레임 좌표 또는 수집 시각이 올바르지 않습니다.")
    return frame, captured_s, pcm


class BrowserInput:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        try:
            with address(self.path) as name:
                self.sock.bind(name)
            self.sock.settimeout(0.1)
        except OSError:
            self.sock.close()
            raise
        return self

    def __exit__(self, *_):
        self.sock.close()
        self.path.unlink(missing_ok=True)

    def chunks(self, limit, stopped, stats, telemetry, stop_signal=None):
        expected = 0
        pending = {}
        last_capture = last_arrival = None
        deadline = time.monotonic() + 3
        telemetry.update(
            browser_reorder_peak_chunks=0,
            browser_reordered_chunks=0,
            browser_duplicate_chunks=0,
        )
        while not stopped.is_set():
            check_browser_stop(stop_signal)
            try:
                packet = self.sock.recv(RELAY_HEADER.size + FRAMES * 2 + 1)
            except TimeoutError:
                if time.monotonic() < deadline:
                    continue
                stats["dropped_chunks"] += bool(pending)
                raise TimeoutError(
                    "브라우저 마이크 연결이 끊겼거나 다음 PCM 블록이 누락됐습니다."
                ) from None
            kind, frame, captured, received = RELAY_HEADER.unpack_from(packet)
            payload = packet[RELAY_HEADER.size :]
            if kind == ABORT:
                raise RuntimeError(
                    payload.decode("utf-8", errors="replace") or "브라우저 입력 중단"
                )
            if kind == FINISH:
                if frame != expected or pending:
                    stats["dropped_chunks"] += 1
                    raise ValueError("종료 프레임과 수신한 PCM 범위가 일치하지 않습니다.")
                stats["stop_reason"] = "requested"
                return
            size = len(payload) // 2
            if kind != PCM or not 0 < size <= FRAMES or frame + size > limit:
                raise ValueError("브라우저 PCM 범위가 올바르지 않습니다.")
            if frame < expected or frame in pending:
                telemetry["browser_duplicate_chunks"] += 1
                continue
            if frame - expected >= WINDOW * FRAMES:
                stats["dropped_chunks"] += 1
                raise ValueError("브라우저 PCM 재정렬 범위를 넘었습니다.")
            pending[frame] = (payload, captured, received)
            if frame != expected:
                telemetry["browser_reordered_chunks"] += 1
                telemetry["browser_reorder_peak_chunks"] = max(
                    telemetry["browser_reorder_peak_chunks"], len(pending)
                )
            while expected in pending:
                data, capture_end, arrival = pending.pop(expected)
                if last_capture is not None and capture_end <= last_capture:
                    raise ValueError("브라우저 마이크 수집 시각이 역전됐습니다.")
                jitter = None
                if last_capture is not None:
                    jitter = (arrival - last_arrival) - (capture_end - last_capture)
                    telemetry["browser_arrival_jitter_s"] = jitter
                last_capture, last_arrival = capture_end, arrival
                deadline = time.monotonic() + 3
                expected += len(data) // 2
                yield (
                    data,
                    {
                        "capture_end_browser_s": capture_end,
                        "http_received_rp5_s": arrival,
                        "arrival_jitter_s": jitter,
                    },
                )
                if expected == limit:
                    stats["stop_reason"] = "duration_limit"
                    return
