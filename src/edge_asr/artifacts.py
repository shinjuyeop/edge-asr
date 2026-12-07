"""파일 해시와 JSON 산출물. 호출자는 새 실행 경로를 확보한 뒤 체크포인트를 갱신한다."""

import hashlib
import json
import tempfile
from pathlib import Path


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: Path):
    return json.loads(path.read_bytes())


def read_json_if_present(path: Path, default=None):
    try:
        return read_json(path)
    except FileNotFoundError:
        return default


def write_json(path: Path, value) -> None:
    """유한한 JSON을 같은 디렉터리에서 원자적으로 교체한다. 실패 시 기존 파일을 보존한다."""
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix="." + path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(text)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def read_jsonl(path: Path) -> list[dict]:
    return list(iter_jsonl(path))


def write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def write_event(handle, row):
    """진행 중 이벤트를 한 줄씩 보존한다. 종료 요약의 원자적 쓰기와 구분한다."""
    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    handle.flush()
