"""RP5가 1배속으로 처리한 동일 발췌 PCM과 Studio 발행 기록으로 MP4를 만든다."""

import argparse
import io
import json
import math
import subprocess
import sys
import tomllib
from bisect import bisect_right
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edge_asr.artifacts import digest, read_jsonl, write_json, write_jsonl
from edge_asr.dataset import Audio, float_digest, pcm_bytes, prepare_track, write_wav
from edge_asr.metrics import character_errors, normalize
from edge_asr.textgrid import label_kind, read_textgrid
from edge_asr.viewer.analysis import visible
from edge_asr.viewer.boundary_errors import paired_word_display, word_display_delays
from edge_asr.viewer.continuity import continuity
from edge_asr.viewer.onsets import annotated_words, matching_word_tiers
from edge_asr.viewer.runs import Run

SOURCE = "seoul-s27f32f2-u0355-0383"
RATE = 16000
# Qwen P8 43번 구간 시작부터 54번 구간의 실제 입력 끝까지.
CLIP_START, CLIP_END = 253289, 945833
CLIP_FRAMES = CLIP_END - CLIP_START
FPS = 60
SIZE = (1920, 1080)
SUMMARY_FRAMES = 5 * FPS
QWEN = "Qwen3-ASR P8"
ZIP = "Zipformer V1.3"
QWEN_RUN = Path("results/optimization/asr-comparison-20261127-01/rp5/replay-pilot-P8")
ZIP_RUN = Path("results/presentation/research-demo-s27-20261211-01/zipformer-run")
QWEN_RECORD_HASHES = {
    "worker.json": "64d8a33bf45b63ef74b2eb650d4bfa28812b439873161375f350d6fd4bb067ea",
    "jobs.jsonl": "55e40f097e9052b8d39460034f3f0e5dfbfa5801892e4de870b4dcf10880736e",
}
INK, GRAY, BLUE, RULE = "#181a1e", "#545b65", "#174fa8", "#d7dce3"


def load_replay(path, kind):
    run = Run(path)
    run.refresh()
    w = run.worker
    if (
        w.get("kind") != kind
        or w.get("status") != "completed"
        or w["telemetry"].get("complete") is not True
        or w["telemetry"].get("dropped_chunks") != 0
        or not run.events
    ):
        raise ValueError(f"정상 완료된 1배속 실행 기록이 필요합니다. {run.path}")
    return run


def reference_timeline(manifest, source):
    start = source["start"] + CLIP_START
    checked = annotated_words(manifest, [source], RATE)[SOURCE]
    row = next(row for row in read_jsonl(manifest) if row["id"] == SOURCE)
    lo, hi = row["source_pcm16_frames"]
    tiers = read_textgrid((manifest.parent / "original" / row["label_member"]).read_bytes()).tiers
    (tier,) = [t for t in tiers if matching_word_tiers([t], lo, hi, source["reference"], RATE)]
    raw = [
        w.text
        for w in tier.intervals
        if max(lo, round(w.start * RATE)) < min(hi, round(w.end * RATE))
        and label_kind(w.text) == "speech"
        and normalize(w.text)
    ]
    words, states, cumulative = [], [], []
    for (a, b, normalized), text in zip(checked, raw, strict=True):
        a, b = a - start, b - start
        if normalize(text) != normalized:
            raise ValueError("표시 Ground Truth와 채점 주석의 단어가 일치해야 합니다.")
        if a >= CLIP_FRAMES:
            break
        if b <= 0:
            continue
        if a < 0 or b > CLIP_FRAMES:
            raise ValueError("발표 음원 경계가 주석 단어 내부에 있습니다.")
        cumulative.append(text)
        words.append((a, b, normalized))
        states.append({"at": a / RATE, "text": " ".join(cumulative), "phase": ""})
    return words, states


def clip_model(run, origin, track, words):
    worker = run.worker
    end = origin + CLIP_FRAMES
    completed = [
        e
        for e in run.events
        if e["type"] == "result"
        and e["kind"] == "final"
        and not e.get("stale_revision")
        and e.get("status") != "cancelled"
    ]
    finals = [e for e in completed if origin < e["end_frame"] <= end]
    if any(
        e["end_frame"] > end
        and e.get("owned_start_frame", e["start_frame"]) < origin + words[-1][1]
        for e in completed
    ):
        raise ValueError("영상 끝 전에 시작해 발췌 범위를 벗어나는 확정 전사가 있습니다.")
    if not finals or any(e["status"] != "success" for e in finals):
        raise ValueError(f"발표 구간의 확정 기록이 비어 있거나 실패했습니다. {run.path}")
    for e in finals:
        lo = min(origin, e.get("owned_start_frame", e["start_frame"]))
        if any(track.samples[lo:origin]):
            raise ValueError("이전 원음에 걸쳐 있는 확정 전사는 구간 CER로 집계할 수 없습니다.")
    ids = {e["segment_id"] for e in finals}
    events = [
        {
            **e,
            **{
                k: e[k] - origin
                for k in ("start_frame", "owned_start_frame", "end_frame")
                if k in e
            },
            "published_s": e["published_s"] - origin / RATE,
            **(
                {"raw_published_s": e["raw_published_s"] - origin / RATE}
                if "raw_published_s" in e
                else {}
            ),
        }
        for e in run.events
        if e["segment_id"] in ids
    ]
    if any(e["end_frame"] > CLIP_FRAMES or e["published_s"] < 0 for e in events):
        raise ValueError("선택한 자막 구간의 입력 또는 발행이 발표 음원 범위를 벗어났습니다.")
    raw = [e for e in events if e["type"] in ("result", "token")]
    native = worker["kind"] == "transducer_paced_replay"
    options = dict(
        events=events,
        policy="live" if native else "raw",
        native=native,
        defer=worker["settings"].get("defer_provisional_punctuation", False),
    )
    timeline = json.loads(
        subprocess.check_output(
            ["node", str(ROOT / "scripts/research_demo_timeline.mjs")],
            input=json.dumps(options).encode(),
        )
    )
    final_text = " ".join(e["hypothesis"] for e in finals)
    score = character_errors("".join(w[2] for w in words), final_text)
    clip = {
        **worker,
        "sources": [{"id": SOURCE, "start": 0, "end": CLIP_FRAMES}],
        "audio": {**worker["audio"], "frames": CLIP_FRAMES},
        "segments": [],
    }
    cadence = continuity(clip, raw)["meaningful_fresh_gap_s"]
    word_delay = word_display_delays({SOURCE: words}, raw, RATE)
    last_final = max(e["published_s"] - origin / RATE for e in finals)
    t0 = worker["telemetry"]["t0_monotonic_ns"] / 1e9 + origin / RATE
    samples = [
        e
        for e in read_jsonl(run.path / "thermal.jsonl")
        if 0 <= e["monotonic_s"] - t0 <= max(last_final, CLIP_FRAMES / RATE)
    ]
    return (
        timeline,
        word_delay,
        {
            "source_commit": worker["source_commit"],
            "input_track_sha256": worker["audio"]["sha256"],
            "clip_origin_frame": origin,
            "files_sha256": {
                p.name: digest(p)
                for p in run.path.iterdir()
                if p.name in {"worker.json", "jobs.jsonl", "captions.jsonl", "thermal.jsonl"}
            },
            "segments": sorted(ids),
            "log_counts": dict(Counter(e["type"] for e in events)),
            "score": score,
            "fresh_gap_s": cadence,
            "first_s": min(
                e["published_s"] for e in raw if visible(e) and normalize(e["hypothesis"])
            ),
            "last_final_s": last_final,
            "last_final_after_audio_s": last_final - CLIP_FRAMES / RATE,
            "failed_calls": sum(e["type"] == "result" and e["status"] == "failed" for e in raw),
            "cancelled_calls": sum(
                e["type"] == "result" and e["status"] == "cancelled" for e in raw
            ),
            "dropped_chunks_in_run": worker["telemetry"]["dropped_chunks"],
            "thermal": {
                "samples": len(samples),
                "limited_samples": sum(bool(e["current_limits"]) for e in samples),
                "maximum_c": max(e["temperature_mc"] for e in samples) / 1000,
            },
        },
    )


def font_spec(style):
    path, index, family = subprocess.check_output(
        ["fc-match", "-f", "%{file}\n%{index}\n%{family}", f"Noto Sans CJK KR:style={style}"],
        text=True,
    ).splitlines()
    if "Noto Sans CJK KR" not in family.split(","):
        raise ValueError("Noto Sans CJK KR 글꼴이 필요합니다.")
    return {"path": path, "index": int(index), "sha256": digest(Path(path))}


class Slides:
    def __init__(self, compare, fonts):
        self.compare = compare
        self.fonts = {}
        for style, sizes in {"Regular": (24, 28, 32, 38, 48, 57), "Bold": (32, 39, 48, 65)}.items():
            spec = fonts[style]
            for size in sizes:
                self.fonts[style == "Bold", size] = ImageFont.truetype(
                    spec["path"], size, spec["index"]
                )
        self.rows = ("Ground Truth", ZIP, QWEN) if compare else ("Ground Truth", ZIP)
        self.y = (220, 453, 686) if compare else (240, 566)
        self.base = Image.new("RGB", SIZE, "white")
        draw = ImageDraw.Draw(self.base)
        title = "한국어 스트리밍 자막 비교" if compare else "한국어 스트리밍 자막"
        self.text(draw, (94, 55), title, 65, bold=True)
        input_label = "동일 구간 PCM 1배속" if compare else "원음 1배속"
        self.text(
            draw, (98, 147), f"Raspberry Pi 5  ·  {input_label}  ·  실측 발행 기록 재생", 32, GRAY
        )
        details = {"Ground Truth": "원문 누적 · 단어 주석", QWEN: "CPU + Hailo-8L", ZIP: "CPU Only"}
        for name, y in zip(self.rows, self.y, strict=True):
            draw.line((96, y - 6, 1824, y - 6), fill=RULE, width=2)
            self.text(draw, (98, y + 18), name, 39, BLUE if name == ZIP else INK, bold=True)
            x = 98 + math.ceil(self.fonts[True, 39].getlength(name)) + 26
            self.text(draw, (x, y + 30), details[name], 28, GRAY)

    def text(self, draw, pos, text, size, color=INK, *, bold=False, anchor="lt"):
        draw.text(pos, text, font=self.fonts[bold, size], fill=color, anchor=anchor)

    def caption(self, draw, y, state):
        size = 48 if self.compare else 57
        font = self.fonts[False, size]
        lines, line = [], ""
        for word in state.get("text", "").split():
            joined = (line + " " + word).lstrip()
            if font.getlength(joined) > 1720 and line:
                lines.append(line)
                line = word
            else:
                line = joined
            # 원전사에 띄어쓰기가 없을 수 있으므로 한 글자씩 경계만 찾는다.
            while font.getlength(line) > 1720:
                cut = next(i for i in range(1, len(line) + 1) if font.getlength(line[:i]) > 1720)
                lines.append(line[: cut - 1])
                line = line[cut - 1 :]
        if line:
            lines.append(line)
        # 누적 본문의 끝 두 줄만 보여 주고, 줄이 늘면 윗줄을 화면 밖으로 올린다.
        text_top, line_height = (72, 56) if self.compare else (74, 66)
        for index, text in enumerate(lines[-2:]):
            self.text(draw, (100, y + text_top + index * line_height), text, size)

    def playing(self, states, tick):
        frame = self.base.copy()
        draw = ImageDraw.Draw(frame)
        for key, y in zip(self.rows, self.y, strict=True):
            state = states[key]
            self.caption(draw, y, state)
            if key != "Ground Truth":
                phase = state.get("phase", "대기")
                self.text(
                    draw,
                    (1821, y + 28),
                    phase,
                    32,
                    BLUE if phase == "부분" else GRAY,
                    bold=True,
                    anchor="rt",
                )
        duration = CLIP_FRAMES / RATE
        draw.rectangle((97, 936, 1823, 941), fill=RULE)
        progress = min(1, tick / duration)
        if progress:
            draw.rectangle((97, 936, round(97 + 1726 * progress), 941), fill=BLUE)
        audio_time = min(tick, duration)
        self.text(draw, (98, 965), f"원음  {audio_time:04.1f} / {duration:.1f}초", 32)
        status = "재생 중 · 1배속" if tick < duration else f"원음 종료 · 기록 {tick:.1f}초"
        self.text(draw, (1822, 965), status, 32, GRAY, anchor="rt")
        self.text(draw, (98, 1030), "Seoul Corpus · Yun et al. (2015) · CC BY-NC 2.0", 24, GRAY)
        return frame

    def summary(self, metrics):
        frame = Image.new("RGB", SIZE, "white")
        draw = ImageDraw.Draw(frame)
        self.text(draw, (94, 70), "시연 구간 실측 결과", 65, bold=True)
        self.text(
            draw,
            (98, 167),
            f"서울말뭉치 자연발화 1건 · {CLIP_FRAMES / RATE:.1f}초 · RP5 1배속 기록",
            32,
            GRAY,
        )
        models = (ZIP, QWEN) if self.compare else (ZIP,)
        columns = (875, 1460) if self.compare else (970,)
        for name, x in zip(models, columns, strict=True):
            model_label = name if name == QWEN else f"{name} (CPU Only)"
            self.text(draw, (x, 309), model_label, 39, BLUE if name == ZIP else INK, bold=True)
        paired = metrics["paired_word_display"]
        for y, label, note in (
            (386, "문자 오류율 (CER)", "확정 전사 · ko_cer_v1"),
            (
                537,
                "공통 단어 끝 → 표시",
                f"p50 / p95 · 비교 영상과 같은 {paired['common_matched_words']}/{paired['annotated_words']}개"
                if not self.compare
                else f"p50 / p95 · 같은 단어 {paired['common_matched_words']}/{paired['annotated_words']}개",
            ),
            (688, "자막 갱신 간격", "p50 / p95 · 더 최신 PCM을 반영한 갱신"),
        ):
            draw.line((96, y, 1824, y), fill=RULE, width=2)
            self.text(draw, (98, y + 25), label, 39, bold=True)
            self.text(draw, (98, y + 85), note, 28, GRAY)
        for name, x in zip(models, columns, strict=True):
            model = metrics["models"][name]
            score = model["score"]
            delays = paired["baseline_s" if name == QWEN else "candidate_s"]
            self.text(draw, (x, 411), f"{score['cer']:.2%}", 48, bold=True)
            self.text(
                draw, (x, 477), f"{score['errors']} / {score['reference_characters']}자", 28, GRAY
            )
            for y, stats in ((563, delays), (715, model["fresh_gap_s"])):
                if stats["p50"] is not None and stats["p95"] is not None:
                    self.text(
                        draw, (x, y), f"{stats['p50']:.2f} / {stats['p95']:.2f}초", 48, bold=True
                    )
        if self.compare:
            self.text(
                draw,
                (98, 853),
                "Qwen P8은 연속 입력 기록 발췌 · Zipformer는 같은 구간을 독립 입력",
                28,
                GRAY,
            )
            if metrics["models"][QWEN]["thermal"]["limited_samples"]:
                self.text(draw, (98, 897), "Qwen P8은 Hailo-8L 사용 · 당시 열 제한 관측", 28, GRAY)
        self.text(
            draw,
            (98, 954),
            "음원 및 주석  Seoul Corpus · Yun et al. (2015) · OpenSLR 113 · CC BY-NC 2.0",
            28,
            GRAY,
        )
        self.text(
            draw,
            (98, 1001),
            "openslr.org/113  ·  creativecommons.org/licenses/by-nc/2.0  ·  원음 발췌, 자막 합성",
            24,
            GRAY,
        )
        return frame


def png(frame):
    stream = io.BytesIO()
    frame.save(stream, format="PNG", compress_level=1)
    return stream.getvalue()


def render(output, audio, timelines, metrics, fonts, *, compare):
    slides = Slides(compare, fonts)
    active = {name: timelines[name] for name in slides.rows}
    times = {name: [row["at"] for row in rows] for name, rows in active.items()}
    last = max(max(row_times) for row_times in times.values())
    summary_frame = math.ceil((max(last, CLIP_FRAMES / RATE) + 0.9) * FPS)
    frames = summary_frame + SUMMARY_FRAMES
    summary = png(slides.summary(metrics))
    args = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "image2pipe",
        "-framerate",
        str(FPS),
        "-c:v",
        "png",
        "-i",
        "pipe:0",
        "-i",
        str(audio),
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-af",
        "apad",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "16",
        "-profile:v",
        "high",
        "-level:v",
        "4.2",
        "-pix_fmt",
        "yuv420p",
        "-tag:v",
        "avc1",
        "-g",
        str(2 * FPS),
        "-c:a",
        "aac",
        "-profile:a",
        "aac_low",
        "-b:a",
        "128k",
        "-ar",
        "48000",
        "-movflags",
        "+faststart",
        "-t",
        f"{frames / FPS:.9f}",
        "-metadata",
        "comment=Seoul Corpus (Yun et al., 2015), CC BY-NC 2.0, https://www.openslr.org/113/; excerpt with caption overlay.",
        str(output),
    ]
    previous = None
    with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
        for index in range(frames):
            if index >= summary_frame:
                image = summary
            else:
                at = index / FPS
                # 반올림으로 발행 전 프레임에 자막이 나타나지 않게 한다.
                marks = tuple(bisect_right(times[name], at) - 1 for name in active)
                tick = index // (FPS // 10) / 10
                if at >= CLIP_FRAMES / RATE and tick < CLIP_FRAMES / RATE:
                    tick = CLIP_FRAMES / RATE
                key = (marks, tick)
                if key != previous:
                    states = {
                        name: active[name][mark] if mark >= 0 else {}
                        for name, mark in zip(active, marks, strict=True)
                    }
                    image = png(slides.playing(states, tick))
                    previous = key
            encoder.stdin.write(image)
        encoder.stdin.close()
        if encoder.wait():
            raise subprocess.CalledProcessError(encoder.returncode, args)
    return {
        "frames": frames,
        "summary_frame": summary_frame,
        "duration_s": frames / FPS,
        "sha256": digest(output),
    }


def prepare_input(directory, clip, reference):
    relative = directory.resolve().relative_to(ROOT)
    directory.mkdir(parents=True, exist_ok=False)
    wav = directory / "source-excerpt.wav"
    write_wav(wav, pcm_bytes(round(x * 32768) for x in clip.samples))
    write_jsonl(
        directory / "manifest.jsonl",
        [
            {
                "id": f"{SOURCE}-demo",
                "audio_path": str(relative / wav.name),
                "audio_sha256": digest(wav),
                "reference": reference,
            }
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-run", type=Path, default=ROOT / QWEN_RUN)
    parser.add_argument("--zipformer-run", type=Path, default=ROOT / ZIP_RUN)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path, help="새 로컬 결과 폴더")
    action.add_argument("--prepare-input", type=Path, help="RP5 평가용 WAV·manifest를 쓸 새 폴더")
    args = parser.parse_args()
    collection = tomllib.loads((ROOT / "configs/zipformer/comparison_collection.toml").read_text())
    for name, expected in QWEN_RECORD_HASHES.items():
        if digest(args.qwen_run / name) != expected:
            raise ValueError(f"보존된 Qwen P8 기록과 해시가 다릅니다. {args.qwen_run / name}")
    qwen_run = load_replay(args.qwen_run, "qwen3_paced_partial_replay")
    dataset = collection["datasets"]["pilot"]
    track, sources, _ = prepare_track(ROOT, ROOT / dataset["manifest"], gap_s=dataset["gap_s"])
    if qwen_run.worker["audio"] != track.metadata() or qwen_run.worker["sources"] != sources:
        raise ValueError("Studio의 파일럿 PCM 해시 또는 원음 좌표가 Qwen 기록과 다릅니다.")
    (source,) = [s for s in sources if s["id"] == SOURCE]
    origin, end = source["start"] + CLIP_START, source["start"] + CLIP_END
    if any(track.samples[source["end"] : end]):
        raise ValueError("원음 끝 이후에는 기록의 영점 PCM만 발췌할 수 있습니다.")
    samples = track.samples[origin:end]
    clip = Audio(samples, RATE, float_digest(samples))
    annotation = ROOT / collection["studio"]["annotations"]["pilot"]
    words, reference = reference_timeline(annotation, source)
    if args.prepare_input:
        prepare_input(args.prepare_input, clip, reference[-1]["text"])
        return
    zip_run = load_replay(args.zipformer_run, "transducer_paced_replay")
    zip_worker = zip_run.worker
    (zip_source,) = zip_worker["sources"]
    if (
        zip_worker["audio"] != clip.metadata()
        or (zip_source["start"], zip_source["end"]) != (0, CLIP_FRAMES)
        or zip_source["reference"] != reference[-1]["text"]
        or zip_worker["config_sha256"]
        != digest(ROOT / "configs/zipformer/cpu-efficient-blank025.toml")
        or zip_worker["input_chunk_ms"] != 80
        or zip_worker["caption_display"]["partial_spacing"]["policy"] != "0.28"
    ):
        raise ValueError("Zipformer V1.3 운영 설정 또는 발췌 PCM·정답이 일치하지 않습니다.")
    qwen = clip_model(qwen_run, origin, track, words)
    zipformer = clip_model(zip_run, 0, clip, words)
    timelines = {"Ground Truth": reference, QWEN: qwen[0], ZIP: zipformer[0]}
    fonts = {style: font_spec(style) for style in ("Regular", "Bold")}
    metrics = {
        "source": SOURCE,
        "source_wav_sha256": source["audio_sha256"],
        "source_local_span_frames": [CLIP_START, CLIP_END],
        "qwen_track_span_frames": [origin, end],
        "track": track.metadata(),
        "excerpt_pcm_sha256": clip.sha256,
        "clip_frames": CLIP_FRAMES,
        "duration_s": CLIP_FRAMES / RATE,
        "fps": FPS,
        "fonts": fonts,
        "models": {QWEN: qwen[2], ZIP: zipformer[2]},
        "paired_word_display": paired_word_display(qwen[1], zipformer[1]),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    wav = args.output / "source-excerpt.wav"
    write_wav(wav, pcm_bytes(round(x * 32768) for x in clip.samples))
    metrics["excerpt_wav_sha256"] = digest(wav)
    if zip_source["audio_sha256"] != metrics["excerpt_wav_sha256"]:
        raise ValueError("렌더링 WAV의 해시가 RP5 입력 WAV와 다릅니다.")
    write_json(args.output / "timeline.json", timelines)
    write_json(args.output / "metrics.json", metrics)
    for compare, filename in (
        (True, "A-qwen-p8-vs-zipformer-v1.3.mp4"),
        (False, "B-zipformer-v1.3.mp4"),
    ):
        print(f"{filename} 렌더링 중", flush=True)
        metrics.setdefault("videos", {})[filename] = render(
            args.output / filename, wav, timelines, metrics, fonts, compare=compare
        )
        write_json(args.output / "metrics.json", metrics)


if __name__ == "__main__":
    main()
