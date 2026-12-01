"""저장한 Zipformer 원문과 독립적인 자막 표기 좌표를 비교한다."""

import argparse
import json
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

from edge_asr.artifacts import digest, read_jsonl
from edge_asr.metrics import distribution, normalize
from edge_asr.qwen.realtime.caption_format import MAX_CHARS, load_formatter
from edge_asr.qwen.viewer.analysis import source_metrics

MARK = re.compile(r"[.!?。？！…]+|[,，;；:：]+")
ASCII_TOKEN = re.compile(r"[A-Za-z0-9.+:/@%-]+")


def positions(text):
    text = unicodedata.normalize("NFC", text)
    length = len(normalize(text))
    spaces, marks = set(), set()
    offsets = [0]
    for char in text:
        at = offsets[-1]
        if char.isspace() and 0 < at < length:
            spaces.add(at)
        offsets.append(at + len(normalize(char)))
    for match in MARK.finditer(text):
        begin, end = match.span()
        if not (
            0 < begin and end < len(text) and text[begin - 1].isdigit() and text[end].isdigit()
        ):
            marks.add((offsets[begin], match[0]))
    return spaces, marks


def counts(wanted, observed):
    return Counter(tp=len(wanted & observed), fp=len(observed - wanted), fn=len(wanted - observed))


def score(total):
    a, b, c = (total[k] for k in ("tp", "fp", "fn"))
    return {
        "tp": a,
        "fp": b,
        "fn": c,
        "precision": a / (a + b) if a + b else None,
        "recall": a / (a + c) if a + c else None,
        "f1": 2 * a / (2 * a + b + c) if a + b + c else None,
    }


def evaluate(run, formatter):
    worker, events = (run / name for name in ("worker.json", "jobs.jsonl"))
    info = json.loads(worker.read_text())
    if info["status"] != "completed" or not info["telemetry"]["complete"]:
        raise ValueError(f"완료된 저장 실행이 필요합니다. {run}")
    raw = read_jsonl(events)
    formatted = []
    coverage, outcomes = Counter(), Counter()
    durations = []
    result = {f"{k}_{v}": Counter() for k in ("spaces", "punctuation") for v in ("raw", "display")}
    for event in raw:
        if event["type"] != "result" or event["kind"] != "final" or event["status"] != "success":
            formatted.append(event)
            continue
        text = event["hypothesis"]
        if len(text) > MAX_CHARS:
            formatted.append(event)
            outcomes["oversize"] += 1
            continue
        start = time.perf_counter()
        display, outcome = formatter(text)
        durations.append(time.perf_counter() - start)
        outcomes[outcome] += 1
        if normalize(display) != normalize(text):
            raise ValueError("원전사 의미 보존 검사 실패")
        a, b = [
            [value for value in ASCII_TOKEN.findall(sentence) if any(c.isalnum() for c in value)]
            for sentence in (text, display)
        ]
        if a != b:
            raise ValueError(f"ASCII 수치·단위·약어의 토큰 경계 변경: {a!r}, {b!r}")
        formatted.append({**event, "hypothesis": display})
    examples = []
    pairs = zip(
        source_metrics(info["sources"], raw)["rows"],
        source_metrics(info["sources"], formatted)["rows"],
        strict=True,
    )
    for before, after in pairs:
        reference = before["reference"]
        text, display = before["final_hypothesis"], after["final_hypothesis"]
        if before["ambiguous_final"]:
            coverage["ambiguous"] += 1
        elif not normalize(reference) or normalize(text) != normalize(reference):
            coverage["different_body"] += 1
        else:
            coverage["same_body"] += 1
            gold_spaces, gold_marks = positions(reference)
            if gold_marks:
                coverage["marked_reference"] += 1
            for arm, version in (("raw", text), ("display", display)):
                spaces, marks = positions(version)
                result[f"spaces_{arm}"].update(counts(gold_spaces, spaces))
                if gold_marks:
                    result[f"punctuation_{arm}"].update(counts(gold_marks, marks))
        if text != display:
            examples.append({"id": before["id"], "raw": text[:160], "display": display[:160]})
    return {
        "sources": len(info["sources"]),
        "pacing_of_input_record": info["input_pacing"],
        "source_commit": info["source_commit"],
        "worker_sha256": digest(worker),
        "events_sha256": digest(events),
        "raw_score": {
            k: v
            for k, v in info["final_transcript_score"].items()
            if not k.startswith("normalized_")
        },
        "coverage": coverage,
        "outcomes": outcomes,
        "metrics": {label: score(values) for label, values in result.items()},
        "offline_format_s": distribution(durations, include_p99=True),
        "examples": examples[:4],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("runs", type=Path, nargs="+")
    opts = parser.parse_args()
    formatter, runtime = load_formatter(opts.runtime)
    rows = {path.name: evaluate(path, formatter) for path in opts.runs}
    print(json.dumps({"runtime": runtime, "runs": rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
