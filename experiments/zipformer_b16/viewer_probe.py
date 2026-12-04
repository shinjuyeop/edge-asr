"""Studio가 장시간 기록을 읽은 뒤 유지하는 PSS와 cursor 응답을 검사한다."""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

from edge_asr.artifacts import write_json
from edge_asr.viewer.runs import Run


def pss():
    for line in Path("/proc/self/smaps_rollup").read_text().splitlines():
        if line.startswith("Pss:"):
            return int(line.split()[1]) / 1024
    raise RuntimeError("PSS unavailable")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.output.exists():
        p.error("새 결과 경로가 필요합니다.")
    start = time.perf_counter()
    run = Run(a.run)
    run.refresh()
    ready = time.perf_counter() - start
    gc.collect()
    idle = pss()
    count = len(run.events)
    h = hashlib.sha256()
    start = time.perf_counter()
    # 같은 서버 cursor와 JSON 내용을 여러 재연결 위치에서 검사한다.
    for cursor in (count, max(0, count - 3), count // 2, 1, 0):
        state = run.snapshot(cursor)
        assert state["terminal"] and len(state["events"]) == state["cursor"] - cursor
        for row in state["events"]:
            h.update(json.dumps(row, sort_keys=True, ensure_ascii=False).encode())
            h.update(b"\n")
        del state
    write_json(
        a.output,
        {
            "scope": "Host offline Studio replay, worker and browser excluded",
            "events": count,
            "retained_pss_mib": idle,
            "refresh_s": ready,
            "cursor_roundtrip_and_hash_s": time.perf_counter() - start,
            "response_events_sha256": h.hexdigest(),
        },
    )


if __name__ == "__main__":
    main()
