"""Linux glibc와 Python 할당 추적을 진단 실행에서만 표본화한다."""

import ctypes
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
    report = ctypes.CDLL(None).mallinfo2
    report.restype = Mallinfo2
    report.argtypes = []
    stop = Event()
    tracemalloc.start(1)
    with Path(output).open("x") as stream:

        def sample():
            heap = report()
            current, peak = tracemalloc.get_traced_memory()
            write_event(
                stream,
                {
                    "monotonic_s": time.monotonic(),
                    "python_current_bytes": current,
                    "python_peak_bytes": peak,
                    "python_trace_overhead_bytes": tracemalloc.get_tracemalloc_memory(),
                    "glibc": {key: getattr(heap, key) for key, _ in heap._fields_},
                },
            )

        def collect():
            sample()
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
            sample()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
