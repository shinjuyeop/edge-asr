"""Linux glibc와 Python 할당 추적을 진단 실행에서만 표본화한다."""

import ctypes
import gc
import os
import runpy
import sys
import time
import tracemalloc
from pathlib import Path
from threading import Event, Thread

from edge_asr.artifacts import write_event


class Mallinfo2(ctypes.Structure):
    _fields_ = [
        (field, ctypes.c_size_t)
        for field in "arena ordblks smblks hblks hblkhd usmblks fsmblks uordblks fordblks keepcost".split()
    ]


def main(output, cli, args):
    libc = ctypes.CDLL(None)
    report = libc.mallinfo2
    report.restype = Mallinfo2
    report.argtypes = []
    stop = Event()
    tracemalloc.start(1)
    with Path(output).open("x") as stream:

        def sample(phase="running"):
            heap = report()
            current, peak = tracemalloc.get_traced_memory()
            memory = {}
            for line in Path("/proc/self/smaps_rollup").read_text().splitlines():
                key, _, value = line.partition(":")
                if key in ("Rss", "Pss", "Pss_Anon", "Pss_File"):
                    memory[key + "_kib"] = int(value.split()[0])
            write_event(
                stream,
                {
                    "monotonic_s": time.monotonic(),
                    "phase": phase,
                    "memory": memory,
                    "python_current_bytes": current,
                    "python_peak_bytes": peak,
                    "python_trace_overhead_bytes": tracemalloc.get_tracemalloc_memory(),
                    "glibc": {key: getattr(heap, key) for key, _ in heap._fields_},
                },
            )

        def collect():
            sample("initial")
            while not stop.wait(5):
                sample()

        thread = Thread(target=collect, daemon=True)
        thread.start()
        try:
            sys.argv = [cli, *args]
            sys.path.insert(0, str(Path(cli).resolve().parent))
            runpy.run_path(cli, run_name="__main__")
        finally:
            stop.set()
            thread.join()
            sample("replay_exited")
            if os.getenv("B14_HEAP_RECLAIM") == "1":
                gc.collect()
                sample("after_gc")
                trim = libc.malloc_trim
                trim.argtypes = [ctypes.c_size_t]
                trim.restype = ctypes.c_int
                trim(0)
                sample("after_trim")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
