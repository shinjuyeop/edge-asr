"""B2에서 고정한 게시자 가중치 중 B3에서 사용하는 FP32 텐서만 추출한다."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch


def extract(checkpoint, output):
    with checkpoint.open("rb") as source:
        digest = hashlib.sha256()
        while block := source.read(1 << 20):
            digest.update(block)
    if digest.hexdigest() != "55aadb7d30adfd3e51bdca3ffbbaff9889be4acba45a2fc12455b492f25bb85a":
        raise ValueError("B2 체크포인트 해시 불일치")
    model = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)["model"]
    prefixes = (
        "encoder_embed.",
        "encoder.encoders.0.layers.0.feed_forward1.",
        "encoder.encoders.3.encoder.layers.0.feed_forward1.",
    )
    np.savez(output, **{k: v.numpy() for k, v in model.items() if k.startswith(prefixes)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    extract(args.checkpoint, args.output)
