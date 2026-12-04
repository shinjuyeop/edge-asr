"""Fine-tune the pinned icefall model with common manifests and controlled chunk masks."""

import argparse
import json
import os
import random
import time
import wave
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import kaldi_native_fbank as knf
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from edge_asr.artifacts import digest, read_jsonl, write_json
from edge_asr.metrics import character_errors
from experiments.zipformer_b12a.export import RECIPE_COMMIT, load_recipe

ARCHITECTURE = Path("experiments/zipformer_b12a/model-174m.json")
SEED = 20261204


def vocabulary(path):
    table = {
        piece: int(i)
        for piece, i in (line.rsplit(maxsplit=1) for line in path.read_text().splitlines())
    }
    if len(table) != 2460 or table.get("<blk>") != 0 or table.get("▁") != 3:
        raise ValueError("Unexpected published vocabulary")
    if any(len(piece) != 1 for piece, i in table.items() if i > 2):
        raise ValueError("Expected a syllable vocabulary")
    return table


def encode(text, table):
    import unicodedata

    symbols = "▁" + "▁".join(unicodedata.normalize("NFC", text).split())
    if len(symbols) < 2 or any(piece not in table for piece in symbols):
        return None
    return [table[piece] for piece in symbols]


def load_data(manifest, table):
    data, skipped = [], Counter()
    for row in read_jsonl(manifest):
        y = encode(row["reference"], table)
        if y is None:
            skipped["outside_vocabulary"] += 1
        elif len(y) * 4 + 12 >= row["frames"] // 160:
            skipped["target_too_dense"] += 1
        else:
            data.append((row, y))
    if not data:
        raise ValueError(f"Empty data after token validation: {manifest}")
    return data, dict(skipped)


def fbank(path, gain=0.0):
    with wave.open(path) as stream:
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (16000, 1, 2):
            raise ValueError(f"Expected 16kHz mono PCM16: {path}")
        pcm = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype("float32")
    pcm *= (10.0 ** (gain / 20.0)) / 32768.0
    return features(pcm)


def features(pcm):
    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = 16000
    opts.frame_opts.dither = 0.0
    opts.frame_opts.snip_edges = False
    opts.mel_opts.num_bins = 80
    fbank = knf.OnlineFbank(opts)
    fbank.accept_waveform(16000, pcm.tolist())
    fbank.input_finished()
    return torch.from_numpy(np.stack([fbank.get_frame(i) for i in range(fbank.num_frames_ready)]))


def blank_fbank(step):
    rng = np.random.default_rng(SEED + 0x9000 + step)
    sample_count = int(rng.integers(24000, 40001))
    signal = np.zeros(sample_count, dtype=np.float32)
    if step % 4:
        signal = rng.normal(size=sample_count).astype(np.float32)
        if step % 4 == 1:
            signal = np.convolve(signal, np.full(31, 1 / 31, dtype=np.float32), mode="same")
        if step % 4 == 2:
            signal = np.diff(signal, prepend=np.float32(0))
        rms = np.sqrt(np.mean(signal**2))
        signal *= (10 ** (rng.uniform(-62.0, -31.0) / 20.0)) / rms
    return features(signal)


def batch(rows, table, rng=None, blank_step=None):
    gains = [rng.choice([0, 0, 0, -6, -12, -18]) if rng else 0 for _ in rows]
    xs = [fbank(row["audio_path"], gain) for (row, _), gain in zip(rows, gains, strict=True)]
    symbols = [y for _, y in rows]
    if blank_step is not None:
        xs.append(blank_fbank(blank_step))
        symbols.append([])
    lengths = torch.tensor([len(x) for x in xs], dtype=torch.int64, device="cuda")
    return (
        pad_sequence(xs, batch_first=True, padding_value=-23.02585).to("cuda"),
        lengths,
        table(symbols),
        sum(gain < 0 for gain in gains),
    )


def loss(model, x, lengths, target, amp):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        simple, pruned, *_ = model(x, lengths, target, prune_range=5, am_scale=0.0, lm_scale=0.25)
    return simple, pruned


def assign_chunk(model, chunk):
    model.encoder.chunk_size = (chunk,)
    chosen, left_chunks = model.encoder.get_chunk_info()
    if (chosen, left_chunks * chosen) != (chunk, 128):
        raise ValueError("Unexpected chunk or left history from upstream forward")


def prove_masks(model):
    checks = {}
    for chunk in (8, 16):
        assign_chunk(model, chunk)
        prior = 128 // chunk
        mask = model.encoder._get_attn_mask(torch.zeros(160, 1, 1, device="cuda"), chunk, prior)
        if mask[0, chunk - 1].item() or not mask[0, chunk].item():
            raise ValueError("Upstream encoder did not mask future chunks")
        if mask[128, 0].item() or not mask[128 + chunk, 0].item():
            raise ValueError("Upstream encoder did not enforce the left context")
        checks[str(chunk)] = {
            "left_input_frames": 128,
            "scaled_chunk": [chunk // d for d in model.encoder.downsampling_factor],
        }
    return checks


def observe_training_mask(model):
    checked = set()

    def inspect(module, inputs, kwargs):
        if not module.training:
            return
        chunk = kwargs["chunk_size"]
        if chunk in checked:
            return
        mask = kwargs["attn_mask"]
        if mask[0, chunk - 1].item() or not mask[0, chunk].item():
            raise ValueError("Training forward did not receive the selected chunk mask")
        checked.add(chunk)

    model.encoder.encoders[0].register_forward_pre_hook(inspect, with_kwargs=True)
    return checked


@torch.no_grad()
def validate(model, selected, table, ragged, greedy, chunk):
    model.eval()
    assign_chunk(model, chunk)
    decoder = {i: p for p, i in table.items()}
    total = Counter()
    sum_loss = 0.0
    frames = 0
    for i in range(0, len(selected), 4):
        rows = selected[i : i + 4]
        x, lengths, target, _ = batch(rows, ragged)
        simple, pruned = loss(model, x, lengths, target, False)
        sum_loss += (0.5 * simple + pruned).item()
        frames += int(lengths.sum().item())
        encoded, enc_lengths = model.forward_encoder(x, lengths)
        hypotheses = greedy(model, encoded, enc_lengths, blank_penalty=0.25)
        for (row, _), hypothesis in zip(rows, hypotheses, strict=True):
            text = "".join(decoder[token] for token in hypothesis).replace("▁", " ").strip()
            score = character_errors(row["reference"], text)
            total.update(
                {
                    key: score[key]
                    for key in (
                        "substitutions",
                        "insertions",
                        "deletions",
                        "errors",
                        "reference_characters",
                    )
                }
            )
            total["empty"] += not text
    return {
        "loss_per_fbank_frame": sum_loss / frames,
        "files": len(selected),
        **total,
        "cer": total["errors"] / total["reference_characters"],
    }


def append(path, row):
    with path.open("a") as out:
        out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)


def load_model(icefall, checkpoint, tokens):
    options = json.loads(ARCHITECTURE.read_text())
    if digest(checkpoint) != options.pop("checkpoint_sha256"):
        raise ValueError("Invalid initial checkpoint digest")
    revision = options.pop("model_revision")
    recipe = load_recipe(icefall.resolve())
    params = recipe.get_params()
    params.update(vars(recipe.get_parser().parse_args([])))
    params.update(
        options,
        chunk_size="16",
        left_context_frames="128",
        blank_id=0,
        vocab_size=len(tokens),
        causal=True,
        use_transducer=True,
        use_ctc=False,
        use_attention_decoder=False,
    )
    model = recipe.get_model(params)
    raw = torch.load(checkpoint, weights_only=True, mmap=True, map_location="cpu")
    model.load_state_dict(raw["model"], strict=True)
    return model.cuda(), recipe, revision


def arguments():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("icefall", "initial", "tokens", "corpus", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--variant", required=True, choices=("smoke", "t0", "t1", "t2", "t3"))
    cli.add_argument("--steps", type=int, default=96)
    cli.add_argument("--save-every", type=int, default=48)
    cli.add_argument("--eval-files", type=int, default=32)
    cli.add_argument("--micro-batch", type=int, default=3)
    cli.add_argument("--accumulation", type=int, default=2)
    cli.add_argument("--learning-rate", type=float, default=0.000025)
    cli.add_argument("--resume", type=Path)
    cli.add_argument("--fp32", action="store_true")
    return cli.parse_args()


def main():
    args = arguments()
    if min(args.steps, args.save_every, args.eval_files, args.micro_batch, args.accumulation) <= 0:
        raise ValueError("Expected positive training and validation counts")
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("B13 requires local CUDA training")
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    table = vocabulary(args.tokens)
    curves = args.output / "curve.jsonl"
    if not args.resume:
        args.output.mkdir(parents=True)
    model, recipe, revision = load_model(args.icefall, args.initial, table)
    from beam_search import greedy_search_batch
    from train import set_batch_count

    # The released average has no step count. Use mature settings for scheduled modules.
    set_batch_count(model, 100000.0)
    seen_chunks = observe_training_mask(model)
    ragged = recipe.k2.RaggedTensor
    train, rejected_train = load_data(args.corpus / "training.jsonl", table)
    valid, rejected_valid = load_data(args.corpus / "validation.jsonl", table)
    valid = random.Random(SEED).sample(valid, min(len(valid), args.eval_files))
    arm = vars(args).copy()
    arm = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in arm.items()
        if key != "resume"
    }
    config = {
        "config": arm,
        "seed": SEED,
        "revision": revision,
        "icefall": RECIPE_COMMIT,
        "checkpoint_sha256": digest(args.initial),
        "tokens_sha256": digest(args.tokens),
        "training_sha256": digest(args.corpus / "training.jsonl"),
        "validation_sha256": digest(args.corpus / "validation.jsonl"),
        "training_eligible": len(train),
        "validation_files": [r["id"] for r, _ in valid],
        "rejected_training": rejected_train,
        "rejected_validation": rejected_valid,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "k2": version("k2"),
        "gpu": torch.cuda.get_device_name(),
        "gpu_bytes": torch.cuda.get_device_properties(0).total_memory,
        "parameters": sum(p.numel() for p in model.parameters()),
        "strict_load": True,
        "mask_checks": prove_masks(model),
        "optimizer": "AdamW fused",
        "data_gain_db": [0, 0, 0, -6, -12, -18],
    }
    if args.variant == "t3":
        config["negative"] = {
            "per_update": 1,
            "seconds": [1.5, 2.5],
            "rms_dbfs": [-62, -31],
            "sources": ["digital_silence", "low_pass", "high_pass", "broadband"],
            "seed_base": SEED + 0x9000,
            "target": "empty",
        }
    if args.resume:
        previous = json.loads((args.output / "config.json").read_text())
        if config != previous:
            raise ValueError("Resume requires the original manifest, seed and settings")
    else:
        write_json(args.output / "config.json", config)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=0.01, fused=True
    )
    start = 0
    if args.resume:
        state = torch.load(args.resume, weights_only=True, mmap=True, map_location="cpu")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        start = state["step"]
        del state
        last = max((r["step"] for r in read_jsonl(curves) if r.get("checkpoint_sha256")), default=0)
        if start < last:
            raise ValueError("Resume checkpoint precedes a preserved checkpoint")
        append(
            curves,
            {
                "resumed_after_step": start,
                "resume_checkpoint_sha256": digest(args.resume),
            },
        )
    if args.variant == "t0":
        append(
            curves,
            {
                "step": 0,
                "validation": {
                    c: validate(model, valid, table, ragged, greedy_search_batch, c)
                    for c in (16, 8)
                },
            },
        )
        return
    for step in range(start + 1, args.steps + 1):
        torch.manual_seed(SEED + step)
        random.seed(SEED + step)
        rng = random.Random(SEED + step)
        model.train()
        chunk = 8 if args.variant in {"t2", "t3"} and step % 2 == 0 else 16
        assign_chunk(model, chunk)
        optimizer.param_groups[0]["lr"] = args.learning_rate * min(step / 8, 1)
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        mark = time.perf_counter()
        measurements = Counter()
        for micro in range(args.accumulation):
            selected = rng.sample(train, args.micro_batch)
            negative = step if args.variant == "t3" and micro == 0 else None
            x, lengths, target, quieter = batch(selected, ragged, rng, negative)
            simples, pruned = loss(model, x, lengths, target, not args.fp32)
            frames = int(lengths.sum().item())
            ((0.5 * simples + pruned) / frames / args.accumulation).backward()
            measurements.update(
                simple_loss=simples.item(),
                pruned_loss=pruned.item(),
                fbank_frames=frames,
                quieter=quieter,
            )
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=2.0, error_if_nonfinite=True
        )
        optimizer.step()
        torch.cuda.synchronize()
        append(
            curves,
            {
                "step": step,
                "chunk": chunk,
                "lr": optimizer.param_groups[0]["lr"],
                "gradient_norm": norm.item(),
                "seconds": time.perf_counter() - mark,
                "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "observed_training_chunks": sorted(seen_chunks),
                **measurements,
            },
        )
        if step % args.save_every == 0 or step == args.steps:
            path = args.output / f"step-{step:04d}.pt"
            partial = path.with_suffix(".part")
            if path.exists():
                raise FileExistsError(path)
            torch.save(
                {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step},
                partial,
            )
            os.replace(partial, path)
            del partial
            if args.variant == "smoke":
                reloaded = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
                model.load_state_dict(reloaded["model"], strict=True)
                del reloaded
            append(
                curves,
                {
                    "step": step,
                    "checkpoint_sha256": digest(path),
                    "validation": {
                        c: validate(model, valid, table, ragged, greedy_search_batch, c)
                        for c in (16, 8)
                    },
                },
            )


if __name__ == "__main__":
    main()
