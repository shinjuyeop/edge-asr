"""B6-A RP5 통합(sherpa-onnx) 실행 결과를 공식 edge_asr.metrics(ko_cer_v1)로 집계한다."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from edge_asr.artifacts import read_jsonl
from edge_asr.metrics import character_errors, normalize
from edge_asr.qwen.viewer.analysis import source_metrics


def summarize_run(run_dir: Path, manifest_path: Path | None = None) -> dict:
    wj = run_dir / "worker.json"
    w = json.loads(wj.read_text())
    events = read_jsonl(run_dir / "jobs.jsonl")
    rows = source_metrics(w["sources"], events)["rows"]

    tot_err = tot_ref = tot_sub = tot_ins = tot_del = empty_cnt = 0
    per_utt = {}
    for row in rows:
        sc = character_errors(row["reference"], row["final_hypothesis"])
        tot_err += sc["errors"]
        tot_ref += sc["reference_characters"]
        tot_sub += sc["substitutions"]
        tot_ins += sc["insertions"]
        tot_del += sc["deletions"]
        if not normalize(row["final_hypothesis"]):
            empty_cnt += 1
        per_utt[row["id"]] = {
            "errors": sc["errors"],
            "ref_chars": sc["reference_characters"],
            "hyp": row["final_hypothesis"],
            "ref": row["reference"],
            "ambiguous": row["ambiguous_final"],
        }

    # Stream-level final_transcript_score if available
    fts = w.get("final_transcript_score")
    if fts:
        stream_cer = fts["cer"]
        stream_err = fts["errors"]
        stream_ref = fts["reference_characters"]
        stream_sid = (fts["substitutions"], fts["insertions"], fts["deletions"])
    else:
        stream_cer = tot_err / tot_ref if tot_ref else 0.0
        stream_err, stream_ref = tot_err, tot_ref
        stream_sid = (tot_sub, tot_ins, tot_del)

    # Decode step latency (ms)
    ps = w.get("partial_scheduler", {})
    # Extract directly from jobs/telemetry/worker fields
    rr = w.get("replay_resources", {})
    elapsed_s = rr.get("elapsed_s", 0.0)
    cpu_s = rr.get("process_cpu_s", 0.0)
    cpu_pct_4core = (cpu_s / (elapsed_s * 4.0) * 100.0) if elapsed_s > 0 else 0.0
    res = rr.get("resources", {})
    rss_max = res.get("rss_observed_max_mib")
    samples = res.get("rss_samples", [])
    temps = [
        s["temperature_millicelsius"] / 1000.0
        for s in samples
        if s.get("temperature_millicelsius") is not None
    ]
    freqs = [s["cpu0_freq_khz"] for s in samples if s.get("cpu0_freq_khz") is not None]
    # Also check thermal.jsonl for max temp & current limits
    tfile = run_dir / "thermal.jsonl"
    cur_limits = 0
    if tfile.exists():
        for rec in read_jsonl(tfile):
            if rec.get("temperature_mc") is not None:
                temps.append(rec["temperature_mc"] / 1000.0)
            if rec.get("current_limits"):
                cur_limits += 1

    # Decode chunk timing from partial_scheduler or results
    chunk_p50 = chunk_p95 = chunk_max = None
    for k in ("decode_step_s", "step_s", "chunk_decode_s"):
        if k in ps and isinstance(ps[k], dict):
            chunk_p50 = ps[k].get("p50", 0) * 1000.0
            chunk_p95 = ps[k].get("p95", 0) * 1000.0
            chunk_max = ps[k].get("max", 0) * 1000.0
    if chunk_p95 is None:
        # Fallback: check jobs.jsonl inference_s
        inf_ms = [
            e["inference_s"] * 1000.0
            for e in events
            if e.get("inference_s") is not None and e.get("status") == "success"
        ]
        if inf_ms:
            chunk_p50 = float(np.percentile(inf_ms, 50))
            chunk_p95 = float(np.percentile(inf_ms, 95))
            chunk_max = float(np.max(inf_ms))

    # Low-volume breakdown if manifest has gain_db
    by_gain = {}
    if manifest_path and manifest_path.exists():
        mrows = read_jsonl(manifest_path)
        gain_map = {r["id"]: r.get("gain_db", 0) for r in mrows if "gain_db" in r}
        if gain_map:
            buckets = defaultdict(lambda: [0, 0, 0])
            for row in rows:
                g = gain_map.get(row["id"], 0)
                sc = character_errors(row["reference"], row["final_hypothesis"])
                buckets[g][0] += sc["errors"]
                buckets[g][1] += sc["reference_characters"]
                if not normalize(row["final_hypothesis"]):
                    buckets[g][2] += 1
            for g in sorted(buckets, reverse=True):
                e, c, emp = buckets[g]
                by_gain[str(g)] = {
                    "cer": e / c if c else 0.0,
                    "errors": e,
                    "ref_chars": c,
                    "empty": emp,
                }

    fvc = w.get("first_visible_caption_from_track_start_s")
    ffe = w.get("final_from_owned_end_s")
    return {
        "dir": run_dir.name,
        "status": w.get("status"),
        "pacing": w.get("input_pacing"),
        "failed_calls": w.get("failed_calls", 0),
        "dropped_chunks": w.get("telemetry", {}).get("dropped_chunks", 0),
        "current_limits": cur_limits,
        "stream_cer": stream_cer,
        "stream_errors": stream_err,
        "stream_ref_chars": stream_ref,
        "stream_sid": list(stream_sid),
        "row_sum_errors": tot_err,
        "row_sum_ref": tot_ref,
        "empty_utterances": empty_cnt,
        "decode_steps": ps.get("decode_steps"),
        "chunk_p50_ms": chunk_p50,
        "chunk_p95_ms": chunk_p95,
        "chunk_max_ms": chunk_max,
        "elapsed_s": elapsed_s,
        "process_cpu_s": cpu_s,
        "cpu_pct_4core": cpu_pct_4core,
        "rss_max_mib": rss_max,
        "temp_max_c": max(temps) if temps else None,
        "freq_max_khz": max(freqs) if freqs else None,
        "first_caption_s": fvc.get("p50") if isinstance(fvc, dict) else fvc,
        "final_from_end_p95_s": ffe.get("p95") if isinstance(ffe, dict) else ffe,
        "by_gain_db": by_gain,
        "per_utt": per_utt,
    }


def main():
    root = Path(sys.argv[1])
    manifest = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    dirs = (
        [root]
        if (root / "worker.json").exists()
        else sorted(p for p in root.iterdir() if (p / "worker.json").exists())
    )
    out = {}
    for d in dirs:
        s = summarize_run(d, manifest)
        out[d.name] = s
        print(
            f"{d.name:30s} [{s['pacing']:7s}] CER={s['stream_cer'] * 100:5.2f}% ({s['stream_errors']:3d}/{s['stream_ref_chars']:4d}) "
            f"p50/p95={s['chunk_p50_ms'] or 0:5.2f}/{s['chunk_p95_ms'] or 0:5.2f}ms "
            f"CPU={s['process_cpu_s']:6.2f}s ({s['cpu_pct_4core']:5.2f}%) "
            f"RSS={s['rss_max_mib'] or 0:5.1f}MiB Tmax={s['temp_max_c'] or 0:4.1f}C fail={s['failed_calls']}"
        )
        if s["by_gain_db"]:
            parts = [
                f"{g}dB:{v['cer'] * 100:.2f}%({v['errors']}/{v['ref_chars']},emp={v['empty']})"
                for g, v in s["by_gain_db"].items()
            ]
            print("    lowvol:", " | ".join(parts))
        for k in ("fleurs-14278025439467391857", "zeroth-118_003_0862"):
            for uid, u in s["per_utt"].items():
                if k.split("-", 1)[1] in uid:
                    print(
                        f"    [{uid}] err={u['errors']:2d}/{u['ref_chars']:2d} hyp={u['hyp'][:55]}"
                    )
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
