"""저장된 raw 이벤트에서 부분 띄어쓰기 정책의 Host 품질과 비용을 비교한다."""

import argparse
import json
import resource
import time
from collections import Counter
from difflib import SequenceMatcher
from functools import partial
from os.path import commonprefix
from pathlib import Path

from edge_asr.artifacts import digest, iter_jsonl
from edge_asr.captions.format import format_spaces, load_formatter, whitespace_positions
from edge_asr.captions.incremental import (
    POLICIES,
    RecentSpacing,
    SpacingSchedule,
    skeleton,
    split_at,
)
from edge_asr.metrics import distribution, normalize
from experiments.zipformer_b7.evaluate import counts, positions, score


def assess(raw, display, reference):
    text = normalize(raw)
    gold = normalize(reference)
    wanted = positions(reference)[0]
    if gold.startswith(text):
        slots = set(range(1, len(text)))
        mapped = wanted & slots
        group = "same_body_prefix"
    else:
        slots, mapped = set(), set()
        for a, b, length in SequenceMatcher(None, text, gold, autojunk=False).get_matching_blocks():
            slots.update(range(a + 1, a + length))
            mapped.update(a + slot - b for slot in range(b + 1, b + length) if slot in wanted)
        group = "aligned_equal_neighbours"
    return group, counts(mapped, positions(display)[0] & slots), len(slots)


def audit(directory, policy, space):
    jobs = directory / "jobs.jsonl"
    worker = json.loads((directory / "worker.json").read_text())
    if worker["status"] != "completed":
        raise ValueError(f"완료된 원시 실행이 필요합니다. {directory}")
    sources = worker["sources"]
    schedule = SpacingSchedule(policy) if policy else None
    spacing = RecentSpacing()
    latency, lengths = [], []
    counters = Counter()
    scores = {key: Counter() for key in ("same_body_prefix", "aligned_equal_neighbours")}
    last = None
    for row in iter_jsonl(jobs):
        if row["type"] != "result" or row["kind"] != "partial" or row["status"] != "success":
            if row["type"] == "segment_end" or row["type"] == "result" and row["kind"] == "final":
                last = None
            continue
        raw = row["hypothesis"]
        segment = row["segment_id"]
        if not raw:
            last = None
            continue
        if last and last[0] != segment:
            last = None
        out = raw
        if schedule and schedule.due(row):
            start = time.perf_counter()
            out, outcome, length = spacing.propose(segment, raw, space)
            latency.append(time.perf_counter() - start)
            lengths.append(float(length))
            counters[outcome] += 1
            if outcome in ("formatted", "unchanged"):
                spacing.remember(segment, raw, out)
        elif schedule and last:
            previous_raw, previous_display = last[1:]
            keep = len(commonprefix((skeleton(previous_raw), skeleton(raw))))
            prefix, _ = split_at(previous_display, keep)
            _, remainder = split_at(raw, keep)
            out = prefix + remainder
        if skeleton(out) != skeleton(raw):
            raise ValueError(f"원문 변경. {directory} · {row['job_id']}")
        counters["raw_preserved"] += 1
        if last:
            common = len(commonprefix((skeleton(last[1]), skeleton(raw))))
            before, after = (whitespace_positions(text) for text in (last[2], out))
            edits = {offset for offset in before ^ after if offset < common}
            counters["space_edits"] += len(edits)
            counters["space_edit_events"] += bool(edits)
            counters["earlier_edits"] += sum(offset < common - spacing.recent for offset in edits)
        last = segment, raw, out
        owners = [s for s in sources if s["start"] <= row["start_frame"] < s["end"]]
        if len(owners) != 1 or not owners[0]["reference"] or len(owners[0]["reference"]) > 700:
            counters["unscored_no_short_reference"] += 1
        elif row["end_frame"] > owners[0]["end"]:
            counters["unscored_cross_boundary"] += 1
        else:
            group, quality, slots = assess(raw, out, owners[0]["reference"])
            scores[group].update(quality)
            counters[group] += 1
            counters[f"{group}_slots"] += slots
    return {
        "pcm_sha256": worker["audio"]["sha256"],
        "jobs_sha256": digest(jobs),
        "format_s": distribution(latency, include_p99=True),
        "input_chars": distribution(lengths, include_p99=True),
        "counts": dict(counters),
        "quality": {key: score(value) for key, value in scores.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    formatter, meta = load_formatter(args.runtime)
    space = partial(format_spaces, spacer=formatter.keywords["spacer"])
    report = {
        "scope": "host_saved_events_no_realtime_latency",
        "runtime": meta,
        "runs": {
            path.name: {policy or "S0": audit(path, policy, space) for policy in (None, *POLICIES)}
            for path in args.runs
        },
        "host_process_max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
