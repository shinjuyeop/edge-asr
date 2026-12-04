"""측정 프로세스 하나에서 1배속 재생 직전의 PCM 준비만 비교한다."""

import argparse
import resource
import time
from pathlib import Path

from edge_asr.artifacts import write_json
from edge_asr.dataset import prepare_track


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("새 결과 경로가 필요합니다.")
    start = time.perf_counter()
    audio, sources, manifest_sha = prepare_track(Path.cwd(), args.manifest)
    write_json(
        args.output,
        {
            "scope": "Linux Host WAV preparation only, no ASR",
            "elapsed_s": time.perf_counter() - start,
            "max_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "manifest_sha256": manifest_sha,
            "audio": audio.metadata(),
            "coordinates": [[s["id"], s["start"], s["end"]] for s in sources],
        },
    )


if __name__ == "__main__":
    main()
