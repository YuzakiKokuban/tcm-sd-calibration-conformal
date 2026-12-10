"""Low-noise steady-state timing (CUDA events) for the Qwen3.5 attention layer.

Wall-clock timing on a shared GPU proved unreliable; this version uses CUDA
events and a larger sample so the median is defensible.
"""
import argparse
import json
import statistics

import torch

from probe_qwen_fa2 import config, make_batch, sdpa_mask_from
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention


def time_layer(layer, hidden, cos, sin, mask, repeats):
    def step():
        variables = hidden.detach().clone().requires_grad_(True)
        output, _ = layer(variables, position_embeddings=(cos, sin), attention_mask=mask)
        output.float().square().mean().backward()

    step()  # warmup + kernel init
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(repeats):
        start.record()
        step()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / 1000.0)
    return {
        "median_seconds": statistics.median(times),
        "min_seconds": min(times),
        "p25_seconds": statistics.quantiles(times, n=4)[0],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--length", type=int, default=192)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()

    flash = Qwen3_5Attention(config("flash_attention_2"), layer_idx=3).cuda().bfloat16()
    reference = Qwen3_5Attention(config("sdpa"), layer_idx=3).cuda().bfloat16()
    reference.load_state_dict(flash.state_dict())
    flash.train()
    reference.train()

    hidden, cos, sin, valid_mask = make_batch(batch=args.batch, length=args.length)
    out = {"batch": args.batch, "length": args.length, "repeats": args.repeats, "scenarios": {}}

    for name, padded in (("unpadded", False), ("right_padded", True)):
        fa2_mask = valid_mask if padded else None
        ref_mask = sdpa_mask_from(valid_mask) if padded else None
        fa2 = time_layer(flash, hidden, cos, sin, fa2_mask, args.repeats)
        sdpa = time_layer(reference, hidden, cos, sin, ref_mask, args.repeats)
        out["scenarios"][name] = {
            "flash_attention_2": fa2,
            "sdpa": sdpa,
            "speedup_by_median": sdpa["median_seconds"] / fa2["median_seconds"],
        }

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
