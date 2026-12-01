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
from edge_asr.metrics import distribution

MAX_CHARS = 512
MAX_DELAY_S = 0.20
NOTATION = re.compile(r"[A-Za-z0-9.+:/@%-]")
QUESTION = re.compile(r"(?:습니까|입니까|셨나요|했나요|인가요)$")
QUESTION_ENDINGS = {"ᆸ니까", "습니까", "나요", "ᆫ가요", "은가요"}
STATEMENT_ENDINGS = {"다", "는다", "ᆫ다", "ᆸ니다", "습니다", "어요", "아요", "네요", "죠", "거든요"}


def skeleton(text):
    return "".join(text.split())


def whitespace_positions(text):
    positions, offset = set(), 0
    for char in text:
        if char.isspace():
            positions.add(offset)
        else:
            offset += 1
    return positions


def format_caption(raw, spacer, tokenize):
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
    def __init__(self, runtime, output, telemetry):
        self.telemetry = telemetry
        self.counts = Counter()
        self.times, self.delays = [], []
        self.jobs = queue.Queue(maxsize=2)
        self.closing = threading.Event()
        self.discard = threading.Event()
        self.thread = None
        self.metadata = {
            "policy": "kiwi_conservative_v1",
            "max_chars": MAX_CHARS,
            "deadline_s": MAX_DELAY_S,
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
        if row["type"] != "result" or row["kind"] != "final" or row["status"] != "success":
            return
        text = row["hypothesis"]
        if not text.strip():
            return
        if self.thread is None:
            self.counts["unavailable"] += 1
        elif len(text) > MAX_CHARS:
            self.counts["oversize"] += 1
        else:
            try:
                self.jobs.put_nowait(row)
                self.counts["queued"] += 1
            except queue.Full:
                self.counts["queue_full"] += 1

    def _run(self, formatter, output):
        try:
            with output.open("x", encoding="utf-8") as log:
                while not self.discard.is_set():
                    try:
                        row = self.jobs.get(timeout=0.01)
                    except queue.Empty:
                        if self.closing.is_set():
                            return
                        continue
                    self._format(formatter, row, log)
        except OSError:
            self.counts["log_error"] += 1

    def _format(self, formatter, row, log):
        start = time.perf_counter()
        origin = self.telemetry["t0_monotonic_ns"] / 1e9
        if start - origin - row["published_s"] > MAX_DELAY_S:
            self.counts["deadline"] += 1
            return
        try:
            text, outcome = formatter(row["hypothesis"])
        except Exception:
            self.counts["model_error"] += 1
            return
        now = time.perf_counter()
        self.times.append(now - start)
        if self.discard.is_set() or now - origin - row["published_s"] > MAX_DELAY_S:
            self.counts["deadline"] += 1
            return
        self.counts[outcome] += 1
        if outcome != "formatted":
            return
        self.delays.append(now - origin - row["published_s"])
        fields = ("job_id", "revision", "segment_id", "start_frame", "end_frame")
        write_event(
            log,
            {
                **{key: row[key] for key in fields},
                "type": "caption_display",
                "hypothesis": text,
                "raw_published_s": row["published_s"],
                "published_s": now - origin,
                "format_s": now - start,
            },
        )

    def finish(self):
        self.closing.set()
        if self.thread is not None:
            self.thread.join(MAX_DELAY_S + 0.05)
            if self.thread.is_alive():
                self.discard.set()
                self.counts["drain_timeout"] += 1
        return {
            **self.metadata,
            "counts": dict(self.counts),
            "format_s": distribution(self.times[:], include_p99=True),
            "raw_to_display_s": distribution(self.delays[:], include_p99=True),
        }
