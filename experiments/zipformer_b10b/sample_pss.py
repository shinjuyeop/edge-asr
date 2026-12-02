"""별도 프로세스에서 실제 재생 워커의 smaps_rollup을 10초마다 표본화한다."""

import json
import sys
import time
from pathlib import Path

from edge_asr.artifacts import write_event

FIELDS = ("Rss", "Pss", "Pss_Anon", "Pss_File", "Pss_Shmem", "Private_Dirty", "Anonymous", "Swap")


def main(run, output):
    stop_at = time.monotonic() + 2130
    with output.open("x") as stream:
        while time.monotonic() < stop_at:
            try:
                worker = json.loads((run / "worker.json").read_text())
                pid = worker["process_id"]
                if worker["status"] in ("completed", "failed"):
                    return
                proc = Path(f"/proc/{pid}/smaps_rollup")
                sampled = time.monotonic()
                fields = {}
                for line in proc.read_text().splitlines()[1:]:
                    key, _, value = line.partition(":")
                    if key in FIELDS:
                        fields[key + "_kib"] = int(value.split()[0])
                for name in ("jobs", "captions"):
                    path = run / f"{name}.jsonl"
                    fields[f"{name}_bytes"] = path.stat().st_size if path.is_file() else 0
                write_event(
                    stream,
                    {
                        "monotonic_s": sampled,
                        "pid": pid,
                        "worker_status": worker["status"],
                        "t0_monotonic_ns": worker.get("telemetry", {}).get("t0_monotonic_ns"),
                        **fields,
                    },
                )
            except (FileNotFoundError, ProcessLookupError, json.JSONDecodeError):
                guard = run / "execution.json"
                if guard.is_file() and json.loads(guard.read_text()).get("finished_at_utc"):
                    return
            time.sleep(10)


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))
