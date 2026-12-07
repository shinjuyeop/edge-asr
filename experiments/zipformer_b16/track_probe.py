"""측정 프로세스 하나에서 1배속 재생 직전의 PCM 준비만 비교한다."""

import argparse
import resource
import time
from pathlib import Path
from threading import Event, Thread

from edge_asr.artifacts import write_json
from edge_asr.dataset import prepare_track


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gap-s", type=float, default=0)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("새 결과 경로가 필요합니다.")
    samples = []
    stop = Event()

    def sample_pss():
        while True:
            for line in Path("/proc/self/smaps_rollup").read_text().splitlines():
                if line.startswith("Pss:"):
                    samples.append(int(line.split()[1]))
                    break
            if stop.wait(0.02):
                return

    observer = Thread(target=sample_pss)
    observer.start()
    start = time.perf_counter()
    try:
        audio, sources, manifest_sha = prepare_track(Path.cwd(), args.manifest, gap_s=args.gap_s)
        elapsed = time.perf_counter() - start
    finally:
        stop.set()
        observer.join()
    write_json(
        args.output,
        {
            "scope": "Linux WAV preparation, 20 ms PSS samples",
            "elapsed_s": elapsed,
            "max_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "sampled_max_pss_mib": max(samples) / 1024,
            "pss_samples": len(samples),
            "manifest_sha256": manifest_sha,
            "audio": audio.metadata(),
            "coordinates": [[s["id"], s["start"], s["end"]] for s in sources],
        },
    )


if __name__ == "__main__":
    main()
