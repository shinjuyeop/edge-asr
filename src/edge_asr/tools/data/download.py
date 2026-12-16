"""모델·평가 자료를 크기 제한과 재시도 정책에 맞춰 받는다."""

import time
import urllib.error
import urllib.request
from http.client import IncompleteRead
from io import BytesIO
from typing import BinaryIO

from edge_asr import __version__


def download(url: str, output: BinaryIO, limit: int):
    """새 임시 파일 또는 메모리 버퍼에 기록한다. 재시도는 처음부터 시작한다."""
    if limit < 0:
        raise ValueError("다운로드 크기 제한은 0 이상이어야 합니다.")
    request = urllib.request.Request(url, headers={"User-Agent": f"edge-asr/{__version__}"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                output.seek(0)
                output.truncate()
                length = response.headers.get("Content-Length")
                expected = int(length) if length is not None else None
                if expected is not None and expected > limit:
                    raise ValueError("다운로드 크기 제한을 초과했습니다.")
                remaining = limit
                while block := response.read(min(1024 * 1024, remaining + 1)):
                    remaining -= len(block)
                    if remaining < 0:
                        raise ValueError("다운로드 크기 제한을 초과했습니다.")
                    output.write(block)
                if expected is not None and output.tell() != expected:
                    raise IncompleteRead(b"", expected - output.tell())
                return response.headers
        except urllib.error.HTTPError as error:
            if attempt == 2 or error.code not in (429, 500, 502, 503, 504):
                raise
            error.close()
        except (urllib.error.URLError, TimeoutError, IncompleteRead) as error:
            if attempt == 2:
                raise OSError(f"다운로드 실패 · {error}") from error
        time.sleep(attempt + 1)


def fetch(url: str, limit: int):
    """데이터셋 목록과 짧은 음원은 바이트와 응답 헤더로 전달한다."""
    with BytesIO() as output:
        headers = download(url, output, limit)
        return output.getvalue(), headers
