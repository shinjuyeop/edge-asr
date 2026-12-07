"""별도 프로세스에서 실제 재생 워커의 smaps_rollup을 10초마다 표본화한다."""

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

from edge_asr.artifacts import write_event

FIELDS = ("Rss", "Pss", "Pss_Anon", "Pss_File", "Pss_Shmem", "Private_Dirty", "Anonymous", "Swap")
SYSTEM_FIELDS = ("MemTotal", "MemAvailable", "Cached", "SwapFree")


def read_kib(path, names):
    result = {}
    for line in path.read_text().splitlines():
        key, _, value = line.partition(":")
        if key in names:
            result[key + "_kib"] = int(value.split()[0])
    return result


def replay_processes(worker):
    proc = Path(f"/proc/{worker}")
    guard = int((proc / "stat").read_text().rsplit(")", 1)[1].split()[1])
    children = [
        int(pid) for path in (proc / "task").glob("*/children") for pid in path.read_text().split()
    ]
    processes = [(guard, "guard"), *((pid, "worker_child") for pid in children)]
    records = []
    for pid, role in processes:
        try:
            path = Path(f"/proc/{pid}")
            cmdline = (path / "cmdline").read_bytes()
            if b"multiprocessing.resource_tracker" in cmdline:
                role = "resource_tracker"
            elif b"multiprocessing.spawn" in cmdline:
                role = "feeder"
            records.append(
                {
                    "pid": pid,
                    "role": role,
                    "allowed_cpus": sorted(os.sched_getaffinity(pid)),
                    **read_kib(path / "smaps_rollup", FIELDS),
                }
            )
        except (FileNotFoundError, ProcessLookupError):
            continue
    return records


def read_pmic():
    try:
        adc = subprocess.run(
            ["vcgencmd", "pmic_read_adc"], capture_output=True, text=True, timeout=2, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    return {
        key: float(value)
        for key, value in re.findall(
            r"^\s*(VDD_CORE_A|VDD_CORE_V|EXT5V_V)\s+\w+\(\d+\)=([\d.]+)",
            adc.stdout,
            re.MULTILINE,
        )
    }


def main(run, output, *, system_cpu=False, pmic=False, timeout_s=2130, process_scope=False):
    stop_at = time.monotonic() + timeout_s
    with output.open("x") as stream:
        while time.monotonic() < stop_at:
            try:
                worker = json.loads((run / "worker.json").read_text())
                pid = worker["process_id"]
                if worker["status"] in ("completed", "failed"):
                    return
                proc = Path(f"/proc/{pid}/smaps_rollup")
                sampled = time.monotonic()
                fields = read_kib(proc, FIELDS)
                for name in ("jobs", "captions"):
                    path = run / f"{name}.jsonl"
                    fields[f"{name}_bytes"] = path.stat().st_size if path.is_file() else 0
                if process_scope:
                    fields["allowed_cpus"] = sorted(os.sched_getaffinity(pid))
                    related = replay_processes(pid)
                    fields["related_processes"] = related
                    fields["tree_pss_kib"] = fields["Pss_kib"] + sum(
                        row["Pss_kib"] for row in related
                    )
                    fields["system_memory"] = read_kib(Path("/proc/meminfo"), SYSTEM_FIELDS)
                    v2 = next(
                        (
                            line[3:]
                            for line in Path(f"/proc/{pid}/cgroup").read_text().splitlines()
                            if line.startswith("0::")
                        ),
                        None,
                    )
                    if v2 is not None:
                        cgroup = Path("/sys/fs/cgroup") / v2.lstrip("/")
                        for name in ("memory.current", "memory.max", "memory.swap.max"):
                            if (cgroup / name).is_file():
                                fields[name] = (cgroup / name).read_text().strip()
                if system_cpu:
                    fields["system_cpu_ticks"] = {
                        row[0]: [int(x) for x in row[1:9]]
                        for row in map(str.split, Path("/proc/stat").read_text().splitlines())
                        if row[0].startswith("cpu") and row[0][3:].isdecimal()
                    }
                if pmic:
                    fields["pmic_adc"] = read_pmic()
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
            time.sleep(1 if process_scope and time.monotonic() < stop_at - timeout_s + 30 else 10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--system-cpu", action="store_true")
    parser.add_argument("--pmic", action="store_true")
    parser.add_argument("--timeout-s", type=int, default=2130)
    parser.add_argument("--process-scope", action="store_true")
    args = parser.parse_args()
    main(
        args.run,
        args.output,
        system_cpu=args.system_cpu,
        pmic=args.pmic,
        timeout_s=args.timeout_s,
        process_scope=args.process_scope,
    )
