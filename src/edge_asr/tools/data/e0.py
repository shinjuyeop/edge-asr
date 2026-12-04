"""보존 원본으로 Zipformer E0 평가 manifest를 고정하고 검증한다. ASR 없음."""

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from array import array
from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from edge_asr.artifacts import digest, read_jsonl, write_json, write_jsonl
from edge_asr.dataset import pcm_bytes, prepare_track, write_wav
from edge_asr.metrics import normalize
from edge_asr.textgrid import label_kind, read_textgrid
from edge_asr.tools.data import longform
from edge_asr.viewer.onsets import annotated_words, matching_word_tiers

OUTPUT = Path("data/evaluation/zipformer-e0-20261130-01")
LOCK = Path("results/summaries/zipformer-e0-assets-20261130.json")
B1 = Path("results/optimization/zipformer-b1-20261127-01/inputs")
EVAL = Path("data/evaluation")
PARQUET = Path(
    "results/optimization/asr-comparison-20261127-01/independent-source/common-voice-ko-v26.parquet"
)
PARQUET_SHA = "ff79b810e6225bb97b8f159b89e85f6160013a1e20a626fd41cc2e804fdb3b23"
RATE = 16000
REUSED = {
    "pilot": "pilot",
    "fixed100": "fixed100",
    "seoul8": "seoul8",
    "reading4": "reading4",
    "cv24": "independent",
    "cv36": "holdout",
    "stress": "stress",
}
SUITES = {
    "smoke": ("L0", 2),
    "pilot": ("L1", 2),
    "low-volume": ("L2", 2),
    "natural-extra": ("L2", 2),
    "endpoint": ("L2", 2),
    "text": ("L2", 2),
    "silence": ("L2", 0),
    "long1": ("L2", 0),
    "long5": ("L2", 0),
    "long10": ("L2", 0),
    "fixed100": ("L3", 2),
    "seoul8": ("L2/L3", 2),
    "reading4": ("L3", 2),
    "cv24": ("L3", 2),
    "cv36": ("L3", 2),
    "holdout-fixed": ("L4", 2),
    "long30": ("L5", 0),
    "stress": ("L5", 0),
}


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def priority(seed, key):
    return sha(f"zipformer-e0-v1/{seed}/{key}".encode())


def select(rows, *ids):
    by_id = {row["id"]: row for row in rows}
    return [by_id[key] for key in ids]


def samples(db, pcm):
    """16비트 정수 크기로 변환하고 ties-to-even으로 재양자화한다."""
    gain = 10 ** (db / 20)
    values = array("h")
    values.frombytes(pcm)
    if sys.byteorder != "little":
        values.byteswap()
    gained = array("f", (x / 32768 * gain for x in values))
    return array("h", (round(x * 32768) for x in gained))


def stats(values):
    def dbfs(value):
        return round(20 * math.log10(value / 32768), 4) if value else None

    return {
        "rms_dbfs": dbfs(math.sqrt(sum(x * x for x in values) / len(values))),
        "peak_dbfs": dbfs(max(map(abs, values))),
        "full_scale_samples": sum(x in (-32768, 32767) for x in values),
    }


def derived(stage, relative, sid, pcm, reference, **metadata):
    wav = stage / "wav" / (sid + ".wav")
    write_wav(wav, pcm)
    return {
        "id": sid,
        "audio_path": (relative / "wav" / wav.name).as_posix(),
        "audio_sha256": digest(wav),
        "pcm16_sha256": sha(pcm),
        "frames": len(pcm) // 2,
        "reference": reference,
        **metadata,
    }


def repeat_clip(root, stage, relative, old):
    for row in old:
        label = root / longform.OUTPUT / "original" / row["label_member"]
        tiers = {tier.name: tier for tier in read_textgrid(label.read_bytes()).tiers}
        offset, end = row["source_pcm16_frames"]
        for interval in tiers["utt.ortho."].intervals:
            lo, hi = round(interval.start * RATE), round(interval.end * RATE)
            if not (offset <= lo < hi <= end and 2 * RATE <= hi - lo <= 8 * RATE):
                continue
            if label_kind(interval.text) != "speech":
                continue
            words = [normalize(w) for w in interval.text.split()]
            if not any(a == b and len(a) > 1 for a, b in zip(words, words[1:])):
                continue
            pcm = longform.read_pcm(root / row["audio_path"])
            return derived(
                stage,
                relative,
                row["id"] + "-repeat",
                pcm[2 * (lo - offset) : 2 * (hi - offset)],
                interval.text,
                condition="natural_repeat",
                speaker_id=row["speaker_id"],
                parent_wav_sha256=row["audio_sha256"],
                parent_frames=[lo - offset, hi - offset],
                license=row["license"],
            )
    raise ValueError("기존 서울 8개에서 조건에 맞는 반복 표현 구간이 없습니다.")


def prepare_diagnostics(root, stage, relative, saved):
    pilot, seoul, reading = (saved[key] for key in ("pilot", "seoul8", "reading4"))
    zeros = read_jsonl(root / EVAL / "m23-stress/silence.jsonl")
    noise = read_jsonl(root / EVAL / "m3-vad-20261029-01/identity.jsonl")
    repeat = repeat_clip(root, stage, relative, seoul)
    short = select(pilot, "kss-train-01023", "kss-train-01011")
    yield "smoke", [pilot[0], short[0], pilot[14], repeat, zeros[-2]]
    yield "endpoint", [*short, *pilot[13:15], reading[1], saved["stress"][1], pilot[0]]
    yield "text", [*pilot[2:11], repeat, reading[0], *saved["cv24"][0:3]]
    yield "silence", zeros + [row for row in noise if row["id"].startswith("noise-")]

    chosen = [*pilot[:5], pilot[11], pilot[13], pilot[6]]
    # 긴 자연발화는 별도 계층에 있다. 통제 세트의 2~10분 범위에는 짧은 낭독을 쓴다.
    volume = read_jsonl(root / EVAL / "m30-volume-dev/dev-identity.jsonl")
    prior = {row["id"]: row for row in volume}
    variants = []
    for row in chosen:
        pcm = longform.read_pcm(root / row["audio_path"])
        sid = row["id"].removesuffix("-clean")
        for db in (0, -12, -24, -36):
            integers = samples(db, pcm)
            quiet = pcm_bytes(integers)
            meta = {
                "condition": "controlled_clean" if db == 0 else "controlled_attenuation",
                "gain_db": db,
                "parent_wav_sha256": row["audio_sha256"],
                "parent_pcm16_sha256": sha(pcm),
                "format": "mono 16000 Hz signed PCM16 LE",
                "requantized": db != 0,
                "clipped_by_transform": 0,
                **stats(integers),
            }
            old = prior.get(f"{sid}-quiet24") if db == -24 else None
            if db == 0 or (old and quiet == longform.read_pcm(root / old["audio_path"])):
                source = row if db == 0 else old
                variants.append({**source, **meta, "pcm16_sha256": sha(quiet)})
            else:
                variants.append(
                    derived(stage, relative, f"{sid}-db{db}", quiet, row["reference"], **meta)
                )
    yield "low-volume", variants

    stress = saved["stress"][0]
    yield "long30", [stress]
    cycle = read_jsonl(root / EVAL / "m23-stress/long-120.jsonl")[0]
    kss = read_jsonl(root / EVAL / "kss-dev50/manifest.jsonl")
    members = select(kss, *cycle["source_ids"])
    clips = [longform.read_pcm(root / row["audio_path"]) for row in members]
    gap = bytes(4800 * 2)
    cycle_pcm = gap.join(clips)
    if cycle_pcm != longform.read_pcm(root / cycle["audio_path"]):
        raise ValueError("지속 시험의 원본 PCM 연결과 KSS 정답 순서가 다릅니다.")
    original = root / stress["audio_path"]
    for minutes in (1, 5, 10):
        frames, refs = 0, []
        for index in range(len(clips) * 15):
            member = index % len(clips)
            length = (len(clips[member]) + (len(gap) if member else 0)) // 2
            if frames + length > minutes * 60 * RATE:
                break
            frames += length
            refs.append(members[member]["reference"])
        with wave.open(str(original), "rb") as stream:
            pcm = stream.readframes(frames)
        if pcm != (cycle_pcm * (index // len(clips) + 1))[: 2 * frames]:
            raise ValueError("지속 시험 PCM prefix 해시 검증 실패")
        key = f"long{minutes}"
        yield (
            key,
            [
                derived(
                    stage,
                    relative,
                    f"kss-stress-{key}",
                    pcm,
                    " ".join(refs),
                    condition="stress_prefix_at_complete_sentence",
                    parent_frames=[0, frames],
                    parent_wav_sha256=stress["audio_sha256"],
                    license="CC-BY-NC-SA-4.0",
                )
            ],
        )


def previous_assets(root):
    speakers, references, wavs, pcm = set(), set(), set(), set()
    manifests = sorted((root / EVAL).rglob("*.jsonl")) + sorted((root / B1).glob("*.jsonl"))
    for manifest in manifests:
        for row in read_jsonl(manifest):
            if isinstance(row.get("reference"), str):
                references.add(normalize(row["reference"]))
            if row.get("audio_sha256"):
                wavs.add(row["audio_sha256"])
            if row.get("pcm16_sha256"):
                pcm.add(row["pcm16_sha256"])
            for key in ("speaker_id", "label_member", "id", "audio_path"):
                if match := re.search(r"(?:^|[/_-])(s\d{2})(?:[mf]\d{2}|$)", str(row.get(key, ""))):
                    speakers.add(match[1])
    skipped = []
    waveforms = sorted((root / EVAL).rglob("*.wav")) + sorted((root / "results").rglob("*.wav"))
    for path in waveforms:
        wavs.add(digest(path))
        try:
            pcm.add(sha(longform.read_pcm(path)))
        except (ValueError, wave.Error):
            converted = subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-i",
                    str(path),
                    "-ar",
                    str(RATE),
                    "-ac",
                    "1",
                    "-f",
                    "s16le",
                    "-",
                ],
                capture_output=True,
                check=True,
                timeout=120,
            ).stdout
            pcm.add(sha(converted))
            skipped.append(path.relative_to(root).as_posix())
    return speakers, references, wavs, pcm, skipped


def natural_selection(archive, used, references, *, count=15):
    """음성이나 ASR 출력을 보지 않고 라벨과 화자만으로 선택한다."""
    if count < 1:
        raise ValueError("하나 이상의 자연발화가 필요합니다.")
    options, rejected = [], Counter()
    with ZipFile(archive) as handle:
        for name in sorted(handle.namelist(), key=lambda name: priority("seoul-file", name)):
            if not re.fullmatch(r"s\d{2}[mf]\d{2}[mf]\d.TextGrid", name) or name[:3] in used:
                continue
            try:
                tiers = read_textgrid(handle.read(name)).tiers
                utterances = next(tier.intervals for tier in tiers if tier.name == "utt.ortho.")
            except (StopIteration, ValueError, UnicodeError):
                rejected["unusable_tiers"] += 1
                continue
            candidates = sorted(
                longform.natural_candidates(name, utterances),
                key=lambda row: (abs(row["label_metrics"]["duration_s"] - 60), row["id"]),
            )
            for row in candidates:
                ref = normalize(row["reference"])
                lo, hi = (round(row[f"source_{side}_s"] * RATE) for side in ("start", "end"))
                if ref in references or len(matching_word_tiers(tiers, lo, hi, ref, RATE)) != 1:
                    rejected["reference_or_word_alignment"] += 1
                    continue
                style = "dev" if len(options) < 2 else "holdout"
                options.append({**row, "condition": f"natural_{style}"})
                references.add(ref)
                used.add(row["speaker_id"])
                break
            if len(options) == count:
                return options, [{"rejected": dict(rejected)}]
    raise ValueError(f"서로 다른 서울말뭉치 화자 부족: {len(options)}")


def cv_selection(root, stage, relative, references, wavs, pcms):
    import pyarrow.parquet as pq

    if digest(root / PARQUET) != PARQUET_SHA:
        raise ValueError("보존한 Common Voice Parquet 해시가 다릅니다.")
    ordered = sorted(
        (
            row
            for batch in pq.ParquetFile(root / PARQUET).iter_batches()
            for row in batch.to_pylist()
        ),
        key=lambda row: priority("cv26-test", row["id"]),
    )
    counts = Counter()
    quotas = {"numeric_or_acronym": 4, "named_or_domain": 4, "short": 14, "read": 14}
    for row in ordered:
        itn = row["text_itn"]
        if re.search(r"\d|[A-Z]{2,}", itn):
            kind = "numeric_or_acronym"
        elif re.search(r"서울|평양|인천|한양|부산|일본|중국|미국|기독교|하나님|예수", itn):
            kind = "named_or_domain"
        else:
            kind = "short" if row["duration"] < 4.5 else "read"
        if counts[kind] >= quotas[kind]:
            continue
        raw = bytes(row["audio"]["bytes"])
        with wave.open(BytesIO(raw), "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
                raise ValueError("고정된 Common Voice 원본은 mono PCM16/16kHz여야 합니다.")
            pcm = wav.readframes(wav.getnframes())
        ref, fh, ph = normalize(row["text_tn"]), sha(raw), sha(pcm)
        if not ref or ref in references or fh in wavs or ph in pcms:
            continue
        references.add(ref)
        wavs.add(fh)
        pcms.add(ph)
        counts[kind] += 1
        sid = "cv26-" + row["id"]
        path = relative / "wav" / (sid + ".wav")
        (stage / "wav" / path.name).write_bytes(raw)
        yield {
            "id": sid,
            "audio_path": path.as_posix(),
            "audio_sha256": fh,
            "pcm16_sha256": ph,
            "reference": row["text_tn"],
            "reference_itn": itn,
            "condition": kind,
            "frames": len(pcm) // 2,
            "split": "e0_holdout",
            "dataset": "TeamUNIVA/ko_asr_benchmarks/common_voice_ko/test",
            "revision": "987cedce3de1a73ce286789483fa3fb7778e0164",
            "license": "Mozilla CC0 1.0 / TeamUNIVA CC BY 4.0",
            "speaker_id": None,
        }
        if sum(counts.values()) == sum(quotas.values()):
            return
    raise ValueError(f"Common Voice 층화 할당량 부족: {counts}")


def summarize(root, output, suite, rows):
    level, gap = SUITES[suite]
    audio, sources, manifest_sha = prepare_track(root, output / f"{suite}.jsonl", gap_s=gap)
    return {
        "level": level,
        "clips": len(sources),
        "gap_s": gap,
        "wav_s": sum(row["end"] - row["start"] for row in sources) / RATE,
        "paced_input_s": audio.duration_s,
        "normalized_chars": sum(len(normalize(row["reference"])) for row in sources),
        "manifest_sha256": manifest_sha,
        "input_float32_sha256": audio.sha256,
        "known_speaker_ids": sorted(
            {str(row["speaker_id"]) for row in rows if row.get("speaker_id")}
        ),
        "duplicate_wav_rows": len(rows) - len({row["audio_sha256"] for row in rows}),
    }


def prepare(root, relative):
    output = root / relative
    if not relative.is_relative_to(EVAL) or relative == EVAL:
        raise ValueError("data/evaluation 아래의 새 경로가 필요합니다.")
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(prefix=".e0-", dir=output.parent) as temp:
        stage = Path(temp) / "assets"
        (stage / "wav").mkdir(parents=True)
        (stage / "original").mkdir()
        saved = {}
        for key, name in REUSED.items():
            source = root / B1 / f"{name}.jsonl"
            shutil.copyfile(source, stage / f"{key}.jsonl")
            saved[key] = read_jsonl(source)
        for key, rows in prepare_diagnostics(root, stage, relative, saved):
            write_jsonl(stage / f"{key}.jsonl", rows)

        speakers, refs, wavs, pcms, skipped = previous_assets(root)
        known = sorted(speakers)
        natural = longform.prepare_natural(
            root,
            stage,
            relative,
            selection=lambda archive: natural_selection(archive, speakers, refs),
            keep_original=False,
        )
        for row in natural:
            fh, ph = row["audio_sha256"], row["pcm16_sha256"]
            if fh in wavs or ph in pcms:
                raise ValueError(f"Seoul 원음 중복: {row['id']}")
            wavs.add(fh)
            pcms.add(ph)
        dev, hold = natural[:2], natural[2:]
        write_jsonl(stage / "natural-extra.jsonl", dev)
        hold = [{**row, "split": "e0_holdout"} for row in hold]
        hold.extend(cv_selection(root, stage, relative, refs, wavs, pcms))
        write_jsonl(stage / "holdout-fixed.jsonl", hold)
        stage.rename(output)
        try:
            suites = {}
            owners = {}
            for key in SUITES:
                manifest = output / f"{key}.jsonl"
                rows = read_jsonl(manifest)
                suites[key] = summarize(root, output, key, rows)
                for row in rows:
                    owners.setdefault(row["audio_sha256"], set()).add(key)
                if key in ("seoul8", "natural-extra", "holdout-fixed"):
                    _, sources, _ = prepare_track(root, manifest)
                    labels = (
                        root / longform.OUTPUT / "natural.jsonl" if key == "seoul8" else manifest
                    )
                    words = annotated_words(labels, sources, RATE)
                    natural_rows = [row for row in rows if "label_member" in row]
                    if len(words) != len(natural_rows):
                        raise ValueError(f"단어 주석 누락: {key}")
                    suites[key]["annotated_words"] = sum(map(len, words.values()))
            for key, row in suites.items():
                row["shared_wavs_with"] = dict(
                    sorted(
                        Counter(
                            other
                            for keys in owners.values()
                            if key in keys
                            for other in keys
                            if other != key
                        ).items()
                    )
                )
            write_json(
                output / "catalog.json",
                {
                    "recipe": "zipformer-e0-v1",
                    "suites": suites,
                    "holdout": {
                        "known_previous_seoul_speaker_ids": known,
                        "common_voice_speakers_available": False,
                        "publisher_training_utterance_overlap": "unknown",
                        "prior_wavs_resampled_for_pcm_check": skipped,
                        "unique_previous_wavs_and_selected": len(wavs),
                        "unique_previous_pcm_and_selected": len(pcms),
                        "parquet_sha256": PARQUET_SHA,
                        "conditions": dict(Counter(row["condition"] for row in hold)),
                        "asr_run_during_selection": False,
                    },
                    "local_files": {
                        path.relative_to(output).as_posix(): digest(path)
                        for path in sorted(output.rglob("*"))
                        if path.is_file()
                    },
                },
            )
        except BaseException:
            output.rename(stage)
            raise


def verify(root, output, catalog):
    lock = root / LOCK
    if output == root / OUTPUT and lock.is_file():
        expected = json.loads(lock.read_text())["catalog_sha256"]
        if digest(output / "catalog.json") != expected:
            raise ValueError("커밋에 고정한 E0 카탈로그의 SHA-256이 다릅니다.")
    for name, expected in catalog["local_files"].items():
        if digest(output / name) != expected:
            raise ValueError(f"E0 자산 해시 불일치: {name}")
    for key, expected in catalog["suites"].items():
        audio, _, manifest_sha = prepare_track(
            root, output / f"{key}.jsonl", gap_s=expected["gap_s"]
        )
        if (manifest_sha, audio.sha256) != (
            expected["manifest_sha256"],
            expected["input_float32_sha256"],
        ):
            raise ValueError(f"E0 manifest/PCM 해시 불일치: {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--verify", action="store_true")
    action.add_argument("--suite", choices=SUITES)
    action.add_argument("--list", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    relative = (root / args.output).resolve().relative_to(root)
    output = root / relative
    if not (args.verify or args.suite or args.list):
        prepare(root, relative)
    catalog = json.loads((output / "catalog.json").read_text())
    if args.verify:
        verify(root, output, catalog)
    suites = catalog["suites"]
    if args.suite:
        suites = {args.suite: suites[args.suite]}
    for key, row in suites.items():
        print(
            f"{row['level']} {relative / (key + '.jsonl')} --gap-s {row['gap_s']} "
            f"[{row['clips']} WAV; 1x {row['paced_input_s']:.3f}s]"
        )
