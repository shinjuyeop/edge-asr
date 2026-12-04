"""동일 원음 순서의 장시간 대화 및 재개 스트레스 목록을 고정한다."""

import argparse
import wave
from pathlib import Path

from edge_asr.artifacts import digest, read_jsonl, write_json, write_jsonl

E0 = Path("data/evaluation/zipformer-e0-20261130-01")


def prepare(out):
    out.mkdir()
    pool = []
    for suite in ("natural-extra", "reading4", "smoke", "silence"):
        for row in read_jsonl(E0 / (suite + ".jsonl")):
            path = Path(row["audio_path"])
            if digest(path) != row["audio_sha256"]:
                raise ValueError(row["id"])
            with wave.open(str(path)) as wav:
                pool.append((row, wav.getnframes()))
    receipts = {}
    for seconds in (3600, 10800):
        rows, total = [], 0
        while total < seconds * 16000:
            row, frames = pool[len(rows) % len(pool)]
            rows.append({**row, "id": f"{len(rows)}-{row['id']}"})
            total += frames + 32000
        path = out / f"{seconds}.jsonl"
        write_jsonl(path, rows)
        receipts[str(seconds)] = {
            "sha256": digest(path),
            "sources": len(rows),
            "gap_s": 2,
            "duration_s": total / 16000,
        }
    write_json(out / "recipe.json", receipts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    prepare(p.parse_args().output)
