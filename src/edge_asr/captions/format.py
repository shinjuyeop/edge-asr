"""확정 자막의 원문을 보존하는 선택형 표시 후처리."""

import queue
import re
import sys
import threading
import time
from collections import Counter
from functools import partial
from pathlib import Path

from edge_asr.artifacts import digest, write_event
from edge_asr.captions.incremental import RecentSpacing, SpacingSchedule, skeleton
from edge_asr.captions.sidecar import CaptionSidecar
from edge_asr.metrics import distribution

MAX_CHARS = 512
MAX_DELAY_S = 0.20
NOTATION = re.compile(r"[A-Za-z0-9.+:/@%-]")
QUESTION = re.compile(r"(?:습니까|입니까|셨나요|했나요|인가요)$")
QUESTION_ENDINGS = {"ᆸ니까", "습니까", "나요", "ᆫ가요", "은가요"}
STATEMENT_ENDINGS = {"다", "는다", "ᆫ다", "ᆸ니다", "습니다", "어요", "아요", "네요", "죠", "거든요"}


def whitespace_positions(text):
    positions, offset = set(), 0
    for char in text:
        if char.isspace():
            positions.add(offset)
        else:
            offset += 1
    return positions


def format_spaces(raw, spacer):
    body = skeleton(raw)
    spaced = spacer(raw)
    if skeleton(spaced) != body:
        return raw, "content_rejected"
    existing = whitespace_positions(raw)
    proposed = whitespace_positions(spaced)
    characters = []
    for i, char in enumerate(body):
        protected = i and NOTATION.fullmatch(body[i - 1]) and NOTATION.fullmatch(char)
        if i and i in (existing if protected else proposed):
            characters.append(" ")
        characters.append(char)
    text = "".join(characters)
    return text, "formatted" if text != raw else "unchanged"


def format_caption(raw, spacer, tokenize):
    text, outcome = format_spaces(raw, spacer)
    if outcome == "content_rejected":
        return raw, outcome
    if QUESTION.search(text):
        text += "?"
    elif text and "가" <= text[-1] <= "힣":
        tokens = tokenize(text)
        if tokens and tokens[-1].tag == "EF":
            if tokens[-1].form in QUESTION_ENDINGS:
                text += "?"
            elif tokens[-1].form in STATEMENT_ENDINGS:
                text += "."
    return (text, "formatted") if text != raw else (raw, "unchanged")


def load_formatter(runtime):
    import importlib

    runtime = Path(runtime).resolve(strict=True)
    sys.path.insert(0, str(runtime))
    try:
        package = importlib.import_module("kiwipiepy")
        weights = importlib.import_module("kiwipiepy_model")
        for module in (package, weights):
            if not Path(module.__file__).resolve().is_relative_to(runtime):
                raise ValueError("명시한 Kiwi 실행 자산에서 불러오지 않았습니다.")
        if (package.__version__, weights.__version__) != ("0.25.1", "0.25.0"):
            raise ValueError("Kiwi 0.25.1과 모델 0.25.0이 필요합니다.")
        kiwi = package.Kiwi(num_workers=1, model_type="cong")
        formatter = partial(format_caption, spacer=kiwi.space, tokenize=kiwi.tokenize)
        formatter("확정자막을준비합니다")
        meta = {
            "kiwi": package.__version__,
            "model": weights.__version__,
            "weights_sha256": digest(Path(weights.__file__).parent / "cong.mdl"),
            "runtime": str(runtime),
        }
        return formatter, meta
    finally:
        sys.path.remove(str(runtime))


class CaptionFormatter:
    def __init__(self, runtime, output, telemetry, *, partial_policy=None, compact_log=False):
        self.telemetry = telemetry
        self.counts = Counter()
        self.times, self.delays = [], []
        self.jobs = queue.Queue(maxsize=2)
        self.partial_policy = partial_policy
        self.schedule = SpacingSchedule(partial_policy) if partial_policy else None
        self.recent = RecentSpacing() if partial_policy else None
        self.pending_partial = self.latest_partial = None
        self.spacing_epoch = 0
        self.partial_lock = threading.Lock()
        self.partial_counts = Counter()
        self.partial_times, self.partial_delays, self.partial_lengths = [], [], []
        self.partial_queue_wait = []
        self.sidecar = CaptionSidecar() if compact_log else None
        self.sidecar_write_times = []
        self.wake = threading.Event()
        self.closing = threading.Event()
        self.drained = threading.Event()
        self.discard = threading.Event()
        self.thread = None
        self.metadata = {
            "policy": "kiwi_conservative_v1",
            "max_chars": MAX_CHARS,
            "deadline_s": MAX_DELAY_S,
        }
        if self.sidecar is not None:
            self.metadata["sidecar_encoding"] = "partial_prefix_v1"
        if self.recent is not None:
            self.metadata["partial_spacing"] = {
                "policy": partial_policy,
                "recent_chars": self.recent.recent,
                "context_chars": self.recent.context,
            }
        start = time.perf_counter()
        try:
            formatter, meta = load_formatter(runtime)
            self.metadata.update(meta)
        except Exception as error:
            self.metadata["unavailable"] = f"{type(error).__name__}: {error}"
        else:
            self.thread = threading.Thread(target=self._run, args=(formatter, output), daemon=True)
            self.thread.start()
        self.metadata["load_s"] = time.perf_counter() - start

    def submit(self, row):
        if self.schedule and (
            row["type"] == "segment_end" or row["type"] == "result" and row["kind"] == "final"
        ):
            with self.partial_lock:
                self.latest_partial = self.pending_partial = None
                if row["type"] == "segment_end":
                    self.spacing_epoch += 1
                    self.schedule.previous = None
        if self.schedule and row["type"] == "result" and row["kind"] == "partial":
            with self.partial_lock:
                self.latest_partial = row
                if self.pending_partial is not None:
                    self.partial_counts["coalesced"] += 1
                self.pending_partial = None
                if row["status"] == "success" and not row["hypothesis"].strip():
                    self.spacing_epoch += 1
                    self.schedule.previous = None
                if (
                    self.thread is not None
                    and row["status"] == "success"
                    and row.get("displayed", True)
                    and row["hypothesis"].strip()
                    and self.schedule.due(row)
                ):
                    self.pending_partial = row, self.spacing_epoch
                    self.partial_counts["queued"] += 1
                    self.wake.set()
            return
        if row["type"] != "result" or row["kind"] != "final" or row["status"] != "success":
            return
        text = row["hypothesis"]
        if not text.strip():
            return
        if self.thread is None:
            self.counts["unavailable"] += 1
        elif len(text) > MAX_CHARS and self.recent is None:
            self.counts["oversize"] += 1
        else:
            try:
                self.jobs.put_nowait((row, self.spacing_epoch))
                self.counts["queued"] += 1
                self.wake.set()
            except queue.Full:
                self.counts["queue_full"] += 1

    def _run(self, formatter, output):
        spacer = (
            partial(format_spaces, spacer=formatter.keywords["spacer"]) if self.recent else None
        )
        try:
            with output.open("x", encoding="utf-8") as log:
                while not self.discard.is_set():
                    self.wake.clear()
                    try:
                        item = self.jobs.get_nowait()
                    except queue.Empty:
                        with self.partial_lock:
                            item = self.pending_partial
                            self.pending_partial = None
                    if item is None:
                        if self.closing.is_set():
                            if self.jobs.empty():
                                return
                        else:
                            self.wake.wait()
                    else:
                        row, epoch = item
                        self._format(formatter, row, log, spacer, epoch)
        except OSError:
            self.counts["log_error"] += 1
        finally:
            self.drained.set()

    def _format(self, formatter, row, log, spacer, epoch):
        is_partial = row["kind"] == "partial"
        recent = is_partial or len(row["hypothesis"]) > MAX_CHARS
        counts = self.partial_counts if is_partial else self.counts
        spacing_key = (row["segment_id"], epoch)
        start = time.perf_counter()
        origin = self.telemetry["t0_monotonic_ns"] / 1e9
        queue_wait = start - origin - row["published_s"]
        if is_partial:
            self.partial_queue_wait.append(queue_wait)
        if queue_wait > MAX_DELAY_S:
            counts["deadline"] += 1
            return
        try:
            if recent:
                text, outcome, length = self.recent.propose(spacing_key, row["hypothesis"], spacer)
                if is_partial:
                    self.partial_lengths.append(float(length))
            else:
                text, outcome = formatter(row["hypothesis"])
        except Exception:
            counts["model_error"] += 1
            return
        now = time.perf_counter()
        (self.partial_times if is_partial else self.times).append(now - start)
        if self.discard.is_set() or now - origin - row["published_s"] > MAX_DELAY_S:
            counts["deadline"] += 1
            return
        if is_partial:
            with self.partial_lock:
                if row is not self.latest_partial:
                    counts["superseded"] += 1
                    return
            if outcome in ("formatted", "unchanged"):
                self.recent.remember(spacing_key, row["hypothesis"], text)
        counts[outcome] += 1
        if outcome != "formatted":
            return
        (self.partial_delays if is_partial else self.delays).append(
            now - origin - row["published_s"]
        )
        fields = ("job_id", "revision", "segment_id", "start_frame", "end_frame")
        event = {
            **{key: row[key] for key in fields},
            "type": "caption_display",
            "kind": row["kind"],
            **({"spacing_scope": "recent"} if recent else {}),
            "hypothesis": text,
            "raw_published_s": row["published_s"],
            "published_s": now - origin,
            "format_s": now - start,
        }
        write_start = time.perf_counter()
        write_event(log, self.sidecar.encode(event) if self.sidecar else event)
        self.sidecar_write_times.append(time.perf_counter() - write_start)

    def finish(self):
        self.closing.set()
        self.wake.set()
        if self.thread is not None and not self.drained.wait(MAX_DELAY_S + 0.05):
            self.discard.set()
            self.wake.set()
            self.counts["drain_timeout"] += 1
        report = {
            **self.metadata,
            "counts": dict(self.counts),
            "format_s": distribution(self.times[:], include_p99=True),
            "raw_to_display_s": distribution(self.delays[:], include_p99=True),
            "sidecar_write_s": distribution(self.sidecar_write_times[:], include_p99=True),
        }
        if self.schedule:
            report["partial_spacing"] = {
                **self.metadata["partial_spacing"],
                "counts": dict(self.partial_counts),
                "format_s": distribution(self.partial_times[:], include_p99=True),
                "raw_to_display_s": distribution(self.partial_delays[:], include_p99=True),
                "input_chars": distribution(self.partial_lengths[:], include_p99=True),
                "queue_wait_s": distribution(self.partial_queue_wait[:], include_p99=True),
            }
        return report
