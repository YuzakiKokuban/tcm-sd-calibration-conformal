"""Throwaway same-process FLA timing probe."""
import inspect
import json

import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
from probe_fla import inputs, run


def main():
    values = inputs(batch=1, length=256, key_heads=32, value_heads=32, width=128)
    reference = inspect.unwrap(qwen.torch_chunk_gated_delta_rule)
    optimized = qwen.torch_chunk_gated_delta_rule
    _, _, _, reference_seconds = run(reference, values)
    _, _, _, warmup_seconds = run(optimized, values)
    steady = [run(optimized, values)[3] for _ in range(3)]
    print(json.dumps({
        "shape": [1, 256, 32, 128],
        "reference_forward_backward_seconds": reference_seconds,
        "fla_first_call_seconds": warmup_seconds,
        "fla_steady_forward_backward_seconds": steady,
        "steady_speedup_vs_reference": reference_seconds / (sum(steady) / len(steady)),
    }, indent=2), flush=True)


if __name__ == "__main__":
    torch.cuda.synchronize()
    main()
