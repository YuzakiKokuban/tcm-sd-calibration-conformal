"""Steady-state timing for the Qwen3.5 attention layer: FA2 vs SDPA, padded and not."""
import argparse
import json
import statistics

import torch

from probe_qwen_fa2 import (
    HIDDEN,
    config,
    make_batch,
    run,
    sdpa_mask_from,
)
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention

REPEATS = 5


def bench(layer, hidden, cos, sin, mask):
    run(layer, hidden, cos, sin, mask)  # warmup / kernel init
    torch.cuda.empty_cache()
    times = [run(layer, hidden, cos, sin, mask)[2] for _ in range(REPEATS)]
    return {
        "median_seconds": statistics.median(times),
        "min_seconds": min(times),
        "all_seconds": times,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--length", type=int, default=192)
    args = parser.parse_args()

    flash = Qwen3_5Attention(config("flash_attention_2"), layer_idx=3).cuda().bfloat16()
    reference = Qwen3_5Attention(config("sdpa"), layer_idx=3).cuda().bfloat16()
    reference.load_state_dict(flash.state_dict())
    flash.train()
    reference.train()

    hidden, cos, sin, valid_mask = make_batch(batch=args.batch, length=args.length)
    out = {
        "torch": torch.__version__,
        "repeats": REPEATS,
        "batch": args.batch,
        "length": args.length,
        "scenarios": {},
    }

    for name, padded in (("unpadded", False), ("right_padded", True)):
        fa2_mask = valid_mask if padded else None
        ref_mask = sdpa_mask_from(valid_mask) if padded else None
        fa2 = bench(flash, hidden, cos, sin, fa2_mask)
        sdpa = bench(reference, hidden, cos, sin, ref_mask)
        out["scenarios"][name] = {
            "flash_attention_2": fa2,
            "sdpa": sdpa,
            "speedup_median": sdpa["median_seconds"] / fa2["median_seconds"],
        }

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
