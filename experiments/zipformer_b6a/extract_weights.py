"""epoch-99.pt(SHA-256 검증)와 배포 encoder의 positional encoding 테이블을 NPZ로 추출한다."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

EXPECTED_SHA = "55aadb7d30adfd3e51bdca3ffbbaff9889be4acba45a2fc12455b492f25bb85a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()

    h = hashlib.sha256()
    with args.checkpoint.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    if h.hexdigest() != EXPECTED_SHA:
        raise ValueError(f"Checkpoint SHA mismatch: {h.hexdigest()}")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)["model"]
    # Save all encoder.* and encoder_embed.* weights in float32
    tensors = {
        k: v.detach().cpu().numpy().astype(np.float32)
        for k, v in ckpt.items()
        if k.startswith(("encoder_embed.", "encoder."))
    }
    np.savez(args.output, **tensors)
    print(f"Saved {len(tensors)} encoder FP32 tensors to {args.output}")


if __name__ == "__main__":
    main()
