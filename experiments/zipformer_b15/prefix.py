"""저장된 원본 발행 시계로 표시 전용 접두부의 철회를 검산한다."""

from collections import deque
from os.path import commonprefix

from edge_asr.artifacts import iter_jsonl
from edge_asr.metrics import distribution


def inspect(path, hold_s=0.64):
    history = deque()
    stable = ""
    full_leads = []
    rewrites = finals = segments_with_prefix = 0
    first_full = {}
    for row in iter_jsonl(path):
        if row["type"] not in ("result", "segment_end"):
            continue
        text = row["hypothesis"]
        now = row["published_s"]
        if stable and not text.startswith(stable):
            rewrites += 1
        if row["kind"] == "final":
            if text and row["type"] == "result":
                finals += 1
                segments_with_prefix += bool(stable)
                if stable == text and text in first_full:
                    full_leads.append(now - first_full[text])
            history.clear()
            first_full.clear()
            stable = ""
            continue
        history.append((now, text))
        while len(history) > 1 and history[1][0] <= now - hold_s:
            history.popleft()
        candidate = (
            commonprefix([item[1] for item in history]) if history[0][0] <= now - hold_s else ""
        )
        stable = candidate if len(candidate) >= 4 else ""
        if stable:
            first_full.setdefault(stable, now)
    return {
        "hold_s": hold_s,
        "min_characters": 4,
        "native_finals": finals,
        "finals_with_earlier_prefix": segments_with_prefix,
        "retractions": rewrites,
        "fully_stable_before_final_lead_s": distribution(full_leads),
    }
