"""Throwaway FLA correctness probe; never touches training checkpoints."""
import inspect
import json
import time

import torch

from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen


def inputs(seed=42, batch=1, length=65, key_heads=4, value_heads=4, width=64):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(batch, length, key_heads, width, device="cuda", dtype=torch.bfloat16, generator=generator)
    k = torch.randn(batch, length, key_heads, width, device="cuda", dtype=torch.bfloat16, generator=generator)
    v = torch.randn(batch, length, value_heads, width, device="cuda", dtype=torch.bfloat16, generator=generator)
    g = -torch.nn.functional.softplus(torch.randn(batch, length, value_heads, device="cuda", generator=generator))
    beta = torch.rand(batch, length, value_heads, device="cuda", generator=generator)
    return q, k, v, g, beta


def run(function, values):
    variables = tuple(x.detach().clone().requires_grad_(True) for x in values)
    start = time.perf_counter()
    output, state = function(*variables, output_final_state=True, use_qk_l2norm_in_kernel=True)
    loss = output.float().square().mean()
    loss.backward()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    gradients = tuple(x.grad.detach().clone() for x in variables)
    return output.detach(), state.detach(), gradients, elapsed


def finite(values):
    return all(bool(torch.isfinite(x).all()) for x in values if x is not None)


def difference(left, right):
    a = left.float()
    b = right.float()
    return {
        "max_abs": (a - b).abs().max().item(),
        "mean_abs": (a - b).abs().mean().item(),
        "reference_rms": b.square().mean().sqrt().item(),
    }


def main():
    reference = inspect.unwrap(qwen.torch_chunk_gated_delta_rule)
    optimized = qwen.torch_chunk_gated_delta_rule
    values = inputs()
    ref_out, ref_state, ref_grads, ref_seconds = run(reference, values)
    opt_out, opt_state, opt_grads, opt_seconds = run(optimized, values)
    report = {
        "torch": torch.__version__,
        "triton": __import__("triton").__version__,
        "optimized_module": next(
            cell.cell_contents.__module__
            for cell in optimized.__closure__ or []
            if callable(cell.cell_contents)
            and getattr(cell.cell_contents, "__module__", "").startswith("fla.")
        ),
        "shape": list(ref_out.shape),
        "reference_seconds": ref_seconds,
        "optimized_seconds": opt_seconds,
        "reference_finite": finite((ref_out, ref_state, *ref_grads)),
        "optimized_finite": finite((opt_out, opt_state, *opt_grads)),
        "output_difference": difference(opt_out, ref_out),
        "state_difference": difference(opt_state, ref_state),
        "gradient_differences": [difference(a, b) for a, b in zip(opt_grads, ref_grads)],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
