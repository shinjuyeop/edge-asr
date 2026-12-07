"""명시한 로컬 실행의 증분 읽기·음원 검증과 기존 평가기 실행."""

import fcntl
import json
import math
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
import tomllib
import uuid

from edge_asr.artifacts import digest, write_json, write_jsonl
from edge_asr.browser_microphone import ABORT, FINISH, PCM, relay, unpack_upload
from edge_asr.captions.sidecar import CaptionSidecar
from edge_asr.dataset import load_manifest, prepare_track, write_wav
from edge_asr.replay import QWEN_REPLAY_KIND, REPLAY_KINDS, argument_parser
from edge_asr.viewer.analysis import compact_event, microphone_sources, source_metrics

HYBRID_REPLAY = "hybrid_paced_replay"


def read(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


class Run:
    def __init__(self, path):
        self.path = path.resolve()
        self.id = digest_text(str(self.path))[:16]
        self.worker, self.events, self.summary = {}, [], None
        self.offset, self.stamp = 0, None
        self.caption_offset = 0
        self.caption_sidecar = CaptionSidecar()
        self.failed_calls = self.cancelled_calls = 0
        self.end_s = 0.0
        self.summary_key = None
        self.lock = threading.RLock()
        self.audio_path = None

    def refresh(self):
        with self.lock:
            worker = self.path / "worker.json"
            stat = worker.stat() if worker.exists() else None
            stamp = (stat.st_ino, stat.st_mtime_ns, stat.st_size) if stat else None
            if stamp is not None and stamp != self.stamp:
                self.worker = read(worker)
                # The viewer uses the timed event log. Old receipts duplicate every partial here.
                self.worker.pop("results", None)
                if self.worker.get("input_pacing") == "unpaced":
                    raise ValueError("청취에는 실제 1배속 자막 기록이 필요합니다.")
                if self.worker.get("kind") not in {
                    QWEN_REPLAY_KIND,
                    HYBRID_REPLAY,
                    *REPLAY_KINDS.values(),
                }:
                    raise ValueError("연속 입력 worker.json이 필요합니다.")
                self.stamp = stamp
            log = self.path / "jobs.jsonl"
            if log.exists():
                with log.open("rb") as stream:
                    stream.seek(self.offset)
                    while line := stream.readline():
                        if not line.endswith(b"\n"):
                            break
                        row = json.loads(line)
                        if row["type"] in ("token", "result", "segment_end"):
                            event = compact_event(row)
                            self.events.append(event)
                            self.end_s = max(self.end_s, event.get("published_s", 0))
                            if event["type"] == "result":
                                self.failed_calls += event.get("status") == "failed"
                                self.cancelled_calls += event.get("status") == "cancelled"
                        self.offset = stream.tell()
            captions = self.path / "captions.jsonl"
            if captions.exists():
                with captions.open("rb") as stream:
                    stream.seek(self.caption_offset)
                    while line := stream.readline():
                        if not line.endswith(b"\n"):
                            break
                        row = json.loads(line)
                        if row["type"] == "caption_display":
                            event = self.caption_sidecar.decode(row)
                            self.events.append(event)
                            self.end_s = max(self.end_s, event["published_s"])
                        self.caption_offset = stream.tell()
            key = (self.stamp, len(self.events))
            mic = self.worker.get("input", {}).get("kind") == "microphone"
            if (
                mic or self.worker.get("status") in ("completed", "failed")
            ) and self.summary_key != key:
                sources = (
                    microphone_sources(self.worker, self.events)
                    if mic
                    else self.worker.get("sources", [])
                )
                self.summary = (
                    None
                    if self.worker.get("kind") == HYBRID_REPLAY
                    else source_metrics(sources, self.events)
                )
                self.summary_key = key

    def snapshot(self, cursor=0):
        with self.lock:
            self.refresh()
            w = self.worker
            guard = read(self.path / "execution.json", {})
            complete = bool(w.get("telemetry", {}).get("complete"))
            terminal = w.get("status") in ("completed", "failed") or bool(
                guard.get("finished_at_utc") or read(self.path / "viewer-stop.json")
            )
            status = w.get("status", "preparing")
            if terminal and status not in ("completed", "failed"):
                status = "interrupted"
            return {
                "id": self.id,
                "name": str(self.path),
                "status": status,
                "sources": microphone_sources(w, self.events)
                if w.get("input")
                else w.get("sources", []),
                "input": w.get("input"),
                "capture": w.get("telemetry", {}) if w.get("input") else None,
                "device_status": self.device_status() if w.get("input") else None,
                "audio": w.get("audio"),
                "input_pacing": w.get("input_pacing"),
                "input_chunk_ms": w.get("input_chunk_ms"),
                "caption_scope": w.get("caption_scope"),
                "kind": w.get("kind"),
                "config": w.get("config", {}),
                "settings": w.get("settings", {}),
                "audio_accelerator": w.get("audio_accelerator"),
                "native_decode_steps": (w.get("partial_scheduler") or {}).get("decode_steps"),
                "caption_display": w.get("caption_display"),
                "source_commit": w.get("source_commit"),
                "started_at": guard.get("started_at_utc"),
                "quantization": (w.get("model_metadata") or {}).get("quantization"),
                "cursor": len(self.events),
                "events": self.events[cursor:],
                "summary": self.summary,
                "score": w.get("final_transcript_score") if terminal and complete else None,
                "score_scope": "전체 입력·최종 전사 연결 / 실패 빈 전사 포함 / ko_cer_v1",
                "complete_input": complete,
                "terminal": terminal,
                "dropped_chunks": w.get("telemetry", {}).get("dropped_chunks")
                if terminal or w.get("input")
                else None,
                "failed_calls": self.failed_calls,
                "cancelled_calls": self.cancelled_calls,
                "clock": read(self.path / "clock.json"),
                "scheduled": read(self.path / "viewer-start.json"),
                "error": w.get("error"),
                "stability": w.get("caption_stability"),
                "guard": guard.get("status"),
                "end_s": self.end_s,
            }

    def device_status(self):
        path = self.path / "thermal.jsonl"
        if not path.exists():
            return {}
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 4096))
            rows = stream.read().splitlines(keepends=True)
        return next((json.loads(r) for r in reversed(rows) if r.endswith(b"\n")), {})


def digest_text(text):
    import hashlib

    return hashlib.sha256(text.encode()).hexdigest()


def replay_args(root, profile, output, manifest, *, gap_s=None, microphone=False):
    args = [
        "--config",
        str(root / profile["config"]),
        "--manifest",
        str(manifest),
        "--output",
        str(output),
        "--vad-model",
        str(root / profile["vad_model"]),
    ]
    options = dict(profile.get("replay", {}))
    if microphone:
        # 장치 수집은 stream/producer.jsonl에 실제 수집 프레임을 기록한다.
        options.pop("compact_decoder_log", None)
    if gap_s is not None:
        options["gap_s"] = gap_s
    for key, value in options.items():
        if key in ("output", "config", "manifest", "warmup_manifest", "start_signal", "vad_model"):
            raise ValueError("replay 표에는 연속 입력 옵션만 지정합니다.")
        if key == "partials":
            if value is False:
                args.append("--no-partials")
        elif isinstance(value, bool):
            if value:
                args.append("--" + key.replace("_", "-"))
        else:
            args.extend(["--" + key.replace("_", "-"), str(value)])
    return args


def hailo_worker_prefix(root, profile):
    """선택한 로컬 프로필의 CNN 자산을 확인하고 추론 자식에만 넘긴다."""
    if "hailo" not in profile:
        return []
    if not os.access("/dev/hailo0", os.R_OK | os.W_OK):
        raise ValueError("Hailo 장치가 준비되지 않았습니다. RP5 장치 실행 명령을 확인하세요.")
    options = profile["hailo"]
    paths = {}
    for key in ("preload", "cnn_stack_hef"):
        path = root / options[key]
        if not path.is_file() or digest(path) != options[f"{key}_sha256"]:
            raise ValueError(f"Hailo {key} 자산 경로·해시를 확인하세요: {path}")
        paths[key] = path
    return [
        "env",
        f"LD_PRELOAD={paths['preload']}",
        f"EDGE_ASR_HAILO_CNN_STACK_HEF={paths['cnn_stack_hef']}",
        "EDGE_ASR_HAILO_TEMPERATURE=1",
    ]


class Library:
    def __init__(self, root, runs, profiles, manifests, *, collection=None):
        self.root = root.resolve()
        self.runs, self.profiles, self.samples, self.profile_sources = {}, {}, {}, {}
        self.datasets, self.run_labels = {}, {}
        self.collection_id = collection.name if collection else None
        settings = tomllib.loads(collection.read_text()) if collection else {}
        self.recording_models = settings.get("recording_models")
        self.recording_receipts = {}
        self.allow_microphone = settings.get("allow_microphone", True)
        self.allow_browser_microphone = self.allow_microphone and settings.get(
            "allow_browser_microphone", False
        )
        self.browser_input = None
        self.microphone_profiles = settings.get("microphone_profiles")
        self.microphone_runs = {}
        studio = settings.get("studio", {})
        self.studio_path = self.root / studio.get("index", "results/listener/studio-index.json")
        self.studio_cache, self.studio_stamp = None, None
        self.hailo_last = None
        if history := studio.get("hailo_evidence"):
            saved = read(self.root / history, {})
            self.hailo_last = saved.get("listener", {}).get("listener-hailo-live")
        self.warmup_manifest = settings.get("warmup_manifest")
        profiles = [*profiles, *(self.root / p for p in settings.get("profiles", []))]
        self.process = None
        self.active_id = None
        self.stopping = False
        self.closing = False
        self.active = None
        self.lock = threading.RLock()
        self.cache = self.root / "results/listener"
        self.cache.mkdir(parents=True, exist_ok=True)
        for path in profiles:
            value = tomllib.loads(path.read_text())
            args = replay_args(self.root, value, self.cache / "unused", self.cache / "unused.jsonl")
            argument_parser().parse_args(args)
            self.profiles[path.stem] = value
            self.profile_sources[path.stem] = load_manifest(
                self.root / value["manifest"], self.root
            )[0]
            manifests = [*manifests, self.root / value["manifest"]]
        for key, value in settings.get("datasets", {}).items():
            manifest = self.root / value["manifest"]
            if value.get("optional") and not manifest.is_file():
                continue
            samples, _ = load_manifest(manifest, self.root)
            self.datasets[key] = (value, samples)
            for title, path in value.get("recordings", {}).items():
                if not (self.root / path / "worker.json").is_file():
                    continue
                run = self.add(self.root / path)
                self.run_labels[run.id] = {"title": title, "dataset": key}
            for sample in samples:
                self.samples[sample.id, sample.audio_sha256] = sample
        for path in manifests:
            samples, _ = load_manifest(path, self.root)
            for sample in samples:
                key = (sample.id, sample.audio_sha256)
                self.samples[key] = sample
        for path in runs:
            self.add(path)
        if collection:
            inputs = self.cache / "inputs"
            receipts = list(inputs.glob("listen-*/launch.json"))
            if self.allow_microphone:
                receipts.extend(inputs.glob("microphone-*/launch.json"))
            for receipt in sorted(receipts):
                saved = read(receipt, {})
                if saved.get("collection") != self.collection_id:
                    continue
                output = self.root / "results/optimization/opt3" / receipt.parent.name
                if (output / "worker.json").is_file():
                    self.add_live_record(
                        output,
                        saved["profile_id"],
                        saved["dataset"],
                        microphone=receipt.parent.name.startswith("microphone-"),
                        browser=saved.get("microphone_source") == "browser",
                    )

    def add(self, path):
        value = Run(path)
        self.runs[value.id] = value
        return value

    def add_live_record(self, path, profile_id, dataset, *, microphone=False, browser=False):
        run = self.add(path)
        if microphone:
            source = "브라우저" if browser else "RP5"
            self.microphone_runs[run.id] = (
                f"{source} 녹음 · {path.name.removeprefix('microphone-')}"
            )
        if dataset in self.datasets and profile_id in self.profiles:
            title = self.profiles[profile_id].get("title", profile_id)
            self.run_labels[run.id] = {"title": f"{title} · {path.name}", "dataset": dataset}
        return run

    def state(self, run_id, cursor=0):
        run = self.runs[run_id]
        value = run.snapshot(cursor)
        value["can_stop"] = run.id == self.active_id and bool(
            self.process and self.process.poll() is None
        )
        if self.recording_models is not None and value["terminal"]:
            indexed = next((row for row in self.studio()["items"] if row["id"] == run_id), {})
            dataset, _ = self.datasets.get(self.run_labels.get(run_id, {}).get("dataset"), ({}, ()))
            value["experiment"] = {
                "dataset": dataset.get("title"),
                "stage": indexed.get("stage"),
                "date": indexed.get("date"),
                "cpu_max_khz": indexed.get("conditions", {}).get("cpu_max_khz"),
                "clock_mhz": indexed.get("metrics", {}).get("clock", {}).get("value"),
            }
            value["quantization"] = value["quantization"] or indexed.get("quantization")
        return value

    def recording_choices(self, models, recordings, indexed):
        from edge_asr.viewer.indexer import scope_hash

        def entry(label):
            path = (self.root / recordings[label]).resolve()
            run_id = digest_text(str(path))[:16]
            if run_id not in self.runs or not (path / "jobs.jsonl").is_file():
                return None
            row = indexed.get(run_id)
            if row is None:
                if run_id not in self.recording_receipts:
                    worker = read(path / "worker.json", {})
                    audio, sources = worker.get("audio") or {}, worker.get("sources") or []
                    self.recording_receipts[run_id] = {
                        "status": worker.get("status")
                        if worker.get("telemetry", {}).get("complete")
                        else None,
                        "mode": worker.get("input_pacing", "realtime"),
                        "conditions": {
                            "pcm": audio.get("sha256"),
                            "sources": scope_hash(sources) if sources else None,
                        },
                    }
                row = self.recording_receipts[run_id]
            conditions = row["conditions"]
            if (
                row["status"] != "completed"
                or row["mode"] != "realtime"
                or row.get("complete_input") is False
            ):
                return None
            if not (conditions.get("pcm") and conditions.get("sources")):
                return None
            return {
                "id": run_id,
                "title": label,
                "pcm": conditions["pcm"],
                "sources": conditions["sources"],
            }

        choices = {}
        for model, labels in models.items():
            representative, *history = labels
            if record := entry(representative):
                choices[model] = {
                    "representative": record,
                    "history": [other for label in history if (other := entry(label))],
                }
        return choices

    def catalog(self, *, include_listening=True):
        active = self.active if self.process and self.process.poll() is None else None
        catalog = {
            "active": active,
            "allow_microphone": self.allow_microphone,
            "allow_browser_microphone": self.allow_browser_microphone,
            "microphone_runs": [
                {"id": run_id, "title": title}
                for run_id, title in reversed(self.microphone_runs.items())
                if self.runs[run_id].path.joinpath("worker.json").is_file()
                and self.runs[run_id].path.joinpath("recording.wav").is_file()
                and (active is None or active["id"] != run_id)
            ],
            "hailo": self.hailo_status(),
            "runs": [
                {
                    "id": r.id,
                    "name": str(r.path.relative_to(self.root)),
                    **self.run_labels.get(r.id, {}),
                }
                for r in self.runs.values()
                if r.id not in self.microphone_runs
                or (
                    include_listening
                    and (not self.collection_id or (active or {}).get("id") == r.id)
                )
            ],
            "datasets": [
                {
                    "id": key,
                    "title": value["title"],
                    "live": value.get("live", True),
                    "sources": [{"id": s.id, "reference": s.reference} for s in samples],
                }
                for key, (value, samples) in self.datasets.items()
            ],
            "profiles": [
                {
                    "id": key,
                    "title": p.get("title", key),
                    "config": p["config"],
                    "replay": p.get("replay", {}),
                    "requires_hailo": bool(p.get("hailo") or p.get("zipformer_hailo")),
                    "microphone": self.microphone_profiles is None
                    or key in self.microphone_profiles,
                    "sources": [
                        {"id": s.id, "reference": s.reference}
                        for s in self.samples_for_profile(key, p)
                    ],
                }
                for key, p in self.profiles.items()
            ],
        }
        if include_listening and self.recording_models is not None:
            indexed = {row["id"]: row for row in self.studio()["items"]}
            catalog["recording_models"] = self.recording_models
            for dataset in catalog["datasets"]:
                value, _ = self.datasets[dataset["id"]]
                dataset["listening_title"] = value.get("listening_title", value["title"])
                dataset["listening_category"] = value.get("listening_category")
                dataset["recordings"] = self.recording_choices(
                    value.get("listen_models", {}), value.get("recordings", {}), indexed
                )
        return catalog

    def samples_for_profile(self, key, profile):
        if key not in self.profile_sources:
            self.profile_sources[key] = load_manifest(self.root / profile["manifest"], self.root)[0]
        return self.profile_sources[key]

    def studio(self):
        with self.lock:
            if not self.studio_path.is_file():
                return {"schema_version": 1, "items": [], "details": {}}
            stamp = self.studio_path.stat().st_mtime_ns
            if stamp != self.studio_stamp:
                self.studio_cache = read(self.studio_path)
                self.studio_stamp = stamp
            return self.studio_cache

    def hailo_status(self):
        available = os.access("/dev/hailo0", os.R_OK | os.W_OK)
        if (
            available
            and self.active
            and self.profiles[self.active["profile"]].get("zipformer_hailo")
        ):
            state = self.runs[self.active["id"]].worker
            if state.get("status") in {"ready", "replaying", "completed", "failed"}:
                self.hailo_last = {"status": state["status"], "error": state.get("error")}
        last = self.hailo_last or {}
        failure = (
            (last.get("error") or {}).get("message", "최근 A3n 실행 실패")
            if last.get("status") == "failed"
            else None
        )
        if not available:
            return {
                "status": "unavailable",
                "reason": "Hailo 장치에 접근할 수 없습니다.",
                "last_failure": failure,
            }
        if failure:
            return {"status": "last_failed", "reason": failure}
        if self.hailo_last:
            return {"status": "ready", "reason": "최근 A3n 초기화 확인"}
        return {"status": "detected", "reason": "장치 접근 확인 · 추론 상태 미확인"}

    def audio(self, run):
        with run.lock:
            if run.audio_path:
                return run.audio_path
            run.refresh()
            w = run.worker
            if w.get("input", {}).get("kind") == "microphone":
                if not w.get("audio") or w.get("status") not in ("completed", "failed"):
                    raise ValueError("마이크 녹음 종료 후 재생할 수 있습니다.")
                from edge_asr.dataset import load_audio

                target = run.path / "recording.wav"
                if load_audio(target, 16000).metadata() != w["audio"]:
                    raise ValueError("마이크 녹음 해시·프레임이 실측과 다릅니다.")
                run.audio_path = target
                return target
            if not w.get("sources"):
                raise ValueError("음원 메타데이터 준비 중입니다.")
            directory = self.cache / "audio" / digest_text(str(run.path) + w["audio"]["sha256"])
            directory.mkdir(parents=True, exist_ok=True)
            manifest = directory / "manifest.jsonl"
            rows = []
            for source in w["sources"]:
                sample = self.samples.get((source["id"], source["audio_sha256"]))
                if sample is None:
                    raise ValueError(
                        f"음원 목록에 {source['id']}가 없습니다. --manifest로 등록하세요."
                    )
                rows.append(
                    {
                        "id": sample.id,
                        "reference": source["reference"],
                        "audio_path": str(sample.audio_path),
                        "audio_sha256": sample.audio_sha256,
                    }
                )
            write_jsonl(manifest, rows)
            audio, sources, _ = prepare_track(
                self.root, manifest, gap_s=w["settings"].get("gap_s", 1)
            )
            if sources != w["sources"] or audio.metadata() != w["audio"]:
                raise ValueError("실측 PCM·좌표와 청취 음원이 일치하지 않습니다.")
            target = directory / "audio.wav"
            if not target.exists():
                write_wav(target, (round(x * 32768) for x in audio.samples))
                write_json(
                    directory / "verified.json",
                    {"source_pcm_sha256": audio.sha256, "wav_sha256": digest(target)},
                )
            elif read(directory / "verified.json")["wav_sha256"] != digest(target):
                raise ValueError("기존 청취 WAV 해시가 다릅니다.")
            run.audio_path = target
            return target

    def wait_for_evaluation(self):
        """임시 장치 세션의 수명이 이 서버에서 시작한 평가를 포함하게 한다."""
        with self.lock:
            self.closing = True
            process = self.process
        if process is not None:
            process.wait()

    def launch(self, profile_id, selection, *, microphone=None, dataset=None):
        with self.lock:
            if self.closing:
                raise ValueError("청취 장치 세션을 종료 중입니다.")
            if self.process and self.process.poll() is None:
                raise ValueError("이미 준비 또는 실행 중인 평가가 있습니다.")
            if microphone is not None and not self.allow_microphone:
                raise ValueError("이 청취 목록은 WAV 입력을 사용합니다.")
            source = microphone.get("source", "alsa") if microphone is not None else None
            if microphone is not None and source not in ("alsa", "browser"):
                raise ValueError("마이크 입력 방식을 선택하세요.")
            browser = source == "browser"
            if browser and not self.allow_browser_microphone:
                raise ValueError("이 청취 목록에는 브라우저 마이크가 설정되지 않았습니다.")
            if (
                microphone is not None
                and self.microphone_profiles is not None
                and profile_id not in self.microphone_profiles
            ):
                raise ValueError("마이크 입력을 지원하는 프로필을 선택하세요.")
            if dataset is not None and (dataset not in self.datasets or microphone is not None):
                raise ValueError("등록된 WAV 자료를 선택하세요.")
            if dataset is not None and not self.datasets[dataset][0].get("live", True):
                raise ValueError("이 평가 자료는 완료한 기록을 통해 청취할 수 있습니다.")
            # 부모는 생성 직후 닫고 guard만 보유한다. 실패·완료 뒤 잠금이 남지 않는다.
            with (self.cache / "inference.lock").open("a") as lease:
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise ValueError("다른 청취 서버의 평가가 실행 중입니다.") from None
                profile = self.profiles[profile_id]
                if profile.get("zipformer_hailo") and not os.access(
                    "/dev/hailo0", os.R_OK | os.W_OK
                ):
                    raise ValueError("Hailo 장치가 준비되지 않았습니다. 기존 기록을 선택하세요.")
                worker_prefix = hailo_worker_prefix(self.root, profile)
                cpu_cap = profile.get("cpu_max_khz")
                if cpu_cap is not None and (
                    type(cpu_cap) is not int
                    or cpu_cap not in {1500000, 1800000, 2100000, 2400000}
                    or profile["config"]
                    not in {
                        "configs/zipformer/b12a-native-160-int8.toml",
                        "configs/zipformer/cpu-efficient.toml",
                        "configs/zipformer/cpu-efficient-blank025.toml",
                    }
                ):
                    raise ValueError("CPU 상한은 지원하는 Zipformer CPU 프로필에 적용합니다.")
                gap_s = None
                if dataset is None:
                    samples, _ = load_manifest(self.root / profile["manifest"], self.root)
                else:
                    value, samples = self.datasets[dataset]
                    gap_s = value["gap_s"]
                if microphone is not None:
                    from edge_asr.microphone import devices

                    if not browser and microphone["device"] not in {d["id"] for d in devices()}:
                        raise ValueError("마이크 목록을 새로 확인해 장치를 선택하세요.")
                    seconds, reference = microphone["seconds"], microphone.get("reference", "")
                    if type(seconds) is not int or not 5 <= seconds <= 600:
                        raise ValueError("마이크 입력 제한은5~600초 정수입니다.")
                    if not isinstance(reference, str) or len(reference) > 1000:
                        raise ValueError("정답은1000자 이하 문자열입니다.")
                    reference = reference.strip()
                    selection, samples = "microphone", samples[:1]
                elif selection == "six":
                    samples = samples[:6]
                elif selection != "all":
                    samples = [s for s in samples if s.id == selection]
                if not samples:
                    raise ValueError("선택한 음원이 없습니다.")
                prefix = "microphone" if microphone is not None else "listen"
                identifier = time.strftime(prefix + "-%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
                inputs = self.cache / "inputs" / identifier
                inputs.mkdir(parents=True)
                manifest = inputs / "manifest.jsonl"
                write_jsonl(
                    manifest,
                    [
                        {
                            "id": s.id,
                            "audio_path": str(s.audio_path),
                            "reference": s.reference,
                            "audio_sha256": s.audio_sha256,
                        }
                        for s in samples
                    ],
                )
                output = self.root / "results/optimization/opt3" / identifier
                args = replay_args(
                    self.root,
                    profile,
                    output,
                    manifest,
                    gap_s=gap_s,
                    microphone=microphone is not None,
                )
                args += ["--start-signal", str(output / "viewer-start.json")]
                if dataset is not None and self.warmup_manifest:
                    args += ["--warmup-manifest", str(self.root / self.warmup_manifest)]
                if microphone is not None:
                    args += [
                        "--microphone-device",
                        "브라우저 마이크" if browser else microphone["device"],
                        "--microphone-seconds",
                        str(seconds),
                        "--reference",
                        reference,
                        "--stop-signal",
                        str(output / "viewer-finish.json"),
                    ]
                if browser:
                    private = inputs / "browser-input"
                    private.mkdir(mode=0o700)
                    socket_path = private / "pcm.sock"
                    args += ["--browser-microphone-socket", str(socket_path)]
                argument_parser().parse_args(args)
                script = str(self.root / "scripts/edge_asr.py")
                worker = [*worker_prefix, sys.executable, script, "tools", "replay-qwen3", *args]
                if profile.get("zipformer_hailo"):
                    if (
                        profile["config"] != "configs/zipformer/b4-h0.toml"
                        or microphone is not None
                    ):
                        raise ValueError("A3n 청취에는 고정 B4-H0 설정과 WAV 입력이 필요합니다.")
                    launcher = ["bash", str(self.root / "experiments/zipformer_b3/replay-h0.sh")]
                    check = subprocess.run(
                        [*launcher, "--check"], capture_output=True, text=True, timeout=30
                    )
                    if check.returncode:
                        raise ValueError(check.stderr.strip() or "B4-H0 실행 자산을 확인하세요.")
                    worker = [*launcher, *args[2:]]
                guarded_mic = microphone is not None and cpu_cap is not None
                command = [
                    sys.executable,
                    script,
                    "tools",
                    "thermal-run",
                    "--output",
                    str(output),
                    "--timeout-s",
                    "2100" if cpu_cap is not None and not guarded_mic else "1800",
                    "--temperature-policy",
                    "warn75-stop80" if guarded_mic else "operational",
                    *([] if guarded_mic else ["--skip-temperature-admission"]),
                    "--",
                    *worker,
                ]
                if cpu_cap is not None:
                    command = [
                        "env",
                        f"B5_CPU_MAX_KHZ={cpu_cap}",
                        f"B5_OUT={self.cache}",
                        "bash",
                        str(self.root / "experiments/zipformer_b5_1/run.sh"),
                        "guarded",
                        *command,
                    ]
                write_json(
                    inputs / "launch.json",
                    {
                        "command": command,
                        "profile": profile,
                        "profile_id": profile_id,
                        "dataset": dataset,
                        "collection": self.collection_id,
                        "microphone_source": source,
                        "scope": "청취 도구 동시 실행. 기존 무관측 벤치마크와 구분.",
                    },
                )
                with (inputs / "launcher.log").open("x") as log:
                    self.process = subprocess.Popen(
                        command,
                        cwd=self.root,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        pass_fds=(lease.fileno(),),
                        env={
                            **os.environ,
                            "PYTHONDONTWRITEBYTECODE": "1",
                            "OPENBLAS_NUM_THREADS": "1",
                        },
                    )
                self.active_id = self.add_live_record(
                    output, profile_id, dataset, microphone=microphone is not None, browser=browser
                ).id
                self.browser_input = (
                    (secrets.token_urlsafe(32), socket_path, seconds * 16000) if browser else None
                )
                self.stopping = False
                self.active = {"id": self.active_id, "profile": profile_id, "selection": selection}
                if microphone is not None:
                    self.active["microphone_source"] = source
                if dataset is not None:
                    self.active["dataset"] = dataset
                return self.active_id

    def launch_response(self, profile, selection, *, microphone, dataset):
        with self.lock:
            run_id = self.launch(profile, selection, microphone=microphone, dataset=dataset)
            response = {"id": run_id}
            if self.browser_input:
                response["microphone_token"] = self.browser_input[0]
            return response

    def browser_access(self, run_id, token):
        if not self.browser_input or run_id != self.active_id:
            raise ValueError("진행 중인 브라우저 입력이 없습니다.")
        secret, path, frames = self.browser_input
        if (
            not isinstance(token, str)
            or not token.isascii()
            or not secrets.compare_digest(token, secret)
        ):
            raise PermissionError("이 브라우저에서 준비한 마이크 입력만 조작할 수 있습니다.")
        if self.process.poll() is not None or self.stopping:
            raise ValueError("RP5 브라우저 입력이 종료됐습니다.")
        return path, frames

    def upload_microphone(self, run_id, token, packet, received):
        frame, captured, pcm = unpack_upload(packet)
        with self.lock:
            path, limit = self.browser_access(run_id, token)
            if not (self.runs[run_id].path / "viewer-start.json").exists():
                raise ValueError("마이크 시작을 먼저 눌러 주세요.")
            if frame + len(pcm) // 2 > limit:
                raise ValueError("마이크 녹음 제한을 넘었습니다.")
            relay(path, PCM, frame, captured, received, pcm)
        return {"frame": frame, "received_s": received}

    def finish(self, run_id, *, token=None, frame=None, error=None):
        with self.lock:
            if run_id != self.active_id or not self.process or self.process.poll() is not None:
                raise ValueError("이 서버에서 진행 중인 마이크 입력만 종료할 수 있습니다.")
            run = self.runs[run_id]
            run.refresh()
            if run.worker.get("input", {}).get("kind") != "microphone":
                raise ValueError("마이크 입력이 아닙니다.")
            if self.browser_input:
                path, limit = self.browser_access(run_id, token)
                if not (run.path / "viewer-start.json").exists():
                    raise ValueError("마이크 입력 시작 후 종료할 수 있습니다.")
                if error is not None:
                    if not isinstance(error, str) or len(error) > 160:
                        raise ValueError("마이크 오류 정보가 올바르지 않습니다.")
                    relay(path, ABORT, 0, 0, time.perf_counter(), error.encode())
                else:
                    if type(frame) is not int or not 0 <= frame <= limit:
                        raise ValueError("종료 프레임이 올바르지 않습니다.")
                    relay(path, FINISH, frame, 0, time.perf_counter())
                return {"status": "draining"}
            if run.worker.get("status") not in ("replaying", "draining"):
                raise ValueError("마이크 입력 시작 후 종료할 수 있습니다.")
            path = run.path / "viewer-finish.json"
            if not path.exists():
                write_json(path, {"requested_monotonic_s": time.perf_counter()})
            return {"status": "draining"}

    def stop(self, run_id, *, token=None, microphone_error=None):
        with self.lock:
            if run_id != self.active_id or not self.process:
                raise ValueError("이 서버에서 실행한 평가만 중단할 수 있습니다.")
            if self.process.poll() is None:
                if not self.stopping:
                    if self.browser_input:
                        self.browser_access(run_id, token)
                        if microphone_error is not None and (
                            not isinstance(microphone_error, str) or len(microphone_error) > 160
                        ):
                            raise ValueError("마이크 오류 정보가 올바르지 않습니다.")
                        output = self.runs[run_id].path
                        output.mkdir(parents=True, exist_ok=True)
                        write_json(
                            output / "viewer-finish.json",
                            {
                                "error": microphone_error or "브라우저 마이크 입력을 중단했습니다.",
                            },
                        )
                    else:
                        # guard가 자기 추론 그룹을 정리한다. 정리 중 SIGINT를 반복하지 않는다.
                        self.process.send_signal(signal.SIGINT)
                    self.stopping = True
                try:
                    self.process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    raise ValueError(
                        "이전 평가가 아직 종료 중입니다. 잠시 뒤 다시 시도하세요."
                    ) from None
            if self.stopping:
                run = self.runs[run_id]
                run.path.mkdir(parents=True, exist_ok=True)
                if not (run.path / "viewer-stop.json").exists():
                    write_json(run.path / "viewer-stop.json", {"status": "stopped"})
            return {"status": "stopped"}

    def start(self, run_id, *, token=None, browser_capture=None):
        with self.lock:
            if (
                run_id != self.active_id
                or not self.process
                or self.process.poll() is not None
                or self.stopping
            ):
                raise ValueError("이 서버에서 준비 중인 평가만 시작할 수 있습니다.")
            run = self.runs[run_id]
            run.refresh()
            path = run.path / "viewer-start.json"
            if self.browser_input:
                self.browser_access(run_id, token)
            if path.exists():
                return read(path)
            if run.worker.get("status") != "ready":
                raise ValueError("워밍업·입력 준비가 완료되어야 시작할 수 있습니다.")
            value = {"start_monotonic_s": time.perf_counter() + (0 if self.browser_input else 3)}
            if self.browser_input:
                if not isinstance(browser_capture, dict):
                    raise ValueError("브라우저 샘플링 설정이 필요합니다.")
                rate = browser_capture.get("context_rate")
                track = browser_capture.get("track_rate")
                if (
                    type(rate) is not int
                    or not 8000 <= rate <= 192000
                    or (
                        track is not None
                        and (type(track) is not int or not 8000 <= track <= 192000)
                    )
                ):
                    raise ValueError("브라우저 샘플링 주파수가 올바르지 않습니다.")
                offset, rtt = (
                    browser_capture.get("clock_offset_s"),
                    browser_capture.get("clock_rtt_s"),
                )
                if (
                    any(type(v) not in (int, float) or not math.isfinite(v) for v in (offset, rtt))
                    or rtt < 0
                ):
                    raise ValueError("브라우저 시간 보정값이 올바르지 않습니다.")
                value["browser_capture"] = {
                    "context_rate": rate,
                    "track_rate": track,
                    "clock_offset_s": offset,
                    "clock_rtt_s": rtt,
                }
            write_json(path, value)
            return value
